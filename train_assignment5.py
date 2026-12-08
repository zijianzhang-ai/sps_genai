import argparse
import random
import re
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
BASE_CHECKPOINT = ROOT / "checkpoints_llm"
MAX_PROMPT_TOKENS = 256
MAX_NEW_TOKENS = 24
SEED = 617

def make_prompt(tokenizer, example):
    """Use the same Context / Question / Answer layout as Module 9."""
    context_ids = tokenizer.encode(
        "Context: " + example["context"],
        add_special_tokens=False,
    )
    question_ids = tokenizer.encode(
        "\nQuestion: " + example["question"] + "\nAnswer:",
        add_special_tokens=False,
    )

    context_budget = max(0, MAX_PROMPT_TOKENS - len(question_ids))
    return context_ids[:context_budget] + question_ids

def format_ok(text):
    """The answer has content and its last visible character is !."""
    answer = text.rstrip()
    return answer.endswith("!") and any(char.isalnum() for char in answer)

def normalize_answer(text):
    """Ignore case, spacing and punctuation when comparing answers."""
    return " ".join(re.findall(r"\w+", text.casefold()))

def content_ok(text, references):
    prediction = normalize_answer(text)
    return bool(prediction) and any(
        prediction == normalize_answer(reference)
        for reference in references
    )

def reward(text, references):
    return float(format_ok(text)) + float(content_ok(text, references))

@torch.no_grad()

def generate_answers(model, tokenizer, prompt_ids, group_size=1, sample=False):
    device = next(model.parameters()).device
    inputs = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    # RL samples from the same full distribution used to calculate the loss.
    sampling_options = {}
    if sample:
        sampling_options = {"temperature": 1.0, "top_k": 0, "top_p": 1.0}

    sequences = model.generate(
        input_ids=inputs,
        attention_mask=torch.ones_like(inputs),
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=sample,
        num_return_sequences=group_size,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        **sampling_options,
    )

    # Score only the generated answer, excluding the prompt.
    generated_ids = sequences[:, len(prompt_ids):]
    texts = tokenizer.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return sequences, generated_ids, texts

def evaluate(model, tokenizer, examples, label):
    format_count = 0
    correct_count = 0
    both_count = 0

    for index, example in enumerate(examples):
        prompt_ids = make_prompt(tokenizer, example)
        _, _, texts = generate_answers(model, tokenizer, prompt_ids)
        text = texts[0]

        formatted = format_ok(text)
        correct = content_ok(text, example["answers"]["text"])
        format_count += int(formatted)
        correct_count += int(correct)
        both_count += int(formatted and correct)

        if index < 5:
            print(f"\nQuestion:  {example['question']}")
            print(f"Generated: {text!r}")
            print(f"Reference: {example['answers']['text'][0]!r}")

    total = len(examples)
    print(f"\n[{label}]")
    print(f"Ends with ! : {format_count}/{total} ({format_count / total:.1%})")
    print(f"Correct     : {correct_count}/{total} ({correct_count / total:.1%})")
    print(f"Both        : {both_count}/{total} ({both_count / total:.1%})")

def warmup_step(model, tokenizer, optimizer, example):
    """Show a formatted training answer before reward-based exploration."""
    prompt_ids = make_prompt(tokenizer, example)
    reference = example["answers"]["text"][0].strip()
    formatted_answer = " " + reference.rstrip(".!?").rstrip() + "!"

    answer_ids = tokenizer.encode(formatted_answer, add_special_tokens=False)
    answer_ids.append(tokenizer.eos_token_id)

    device = next(model.parameters()).device
    inputs = torch.tensor([prompt_ids + answer_ids], device=device)
    labels = inputs.clone()
    labels[:, :len(prompt_ids)] = -100  # Learn from the answer tokens only.

    optimizer.zero_grad(set_to_none=True)
    loss = model(input_ids=inputs, labels=labels, use_cache=False).loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.transformer.h[-1].parameters(), 1.0)
    optimizer.step()

def rl_step(model, tokenizer, optimizer, example, group_size):
    """Sample several answers to one question and reward better answers."""
    prompt_ids = make_prompt(tokenizer, example)
    sequences, generated_ids, texts = generate_answers(
        model, tokenizer, prompt_ids, group_size=group_size, sample=True
    )

    scores = torch.tensor(
        [reward(text, example["answers"]["text"]) for text in texts],
        device=sequences.device,
    )

    # Compare each answer with the mean reward of the OTHER answers.
    others_mean = (scores.sum() - scores) / (group_size - 1)
    advantages = scores - others_mean

    if torch.all(advantages == 0).item():
        return scores.tolist(), False

    # EOS means "stop generating". Count the first EOS as a model action.
    # Later EOS values are padding that makes the batch rectangular.
    is_eos = generated_ids.eq(tokenizer.eos_token_id)
    previous_eos_count = is_eos.long().cumsum(dim=1) - is_eos.long()
    active_tokens = previous_eos_count.eq(0)

    # At each position GPT-2 predicts the NEXT token.
    logits = model(input_ids=sequences[:, :-1], use_cache=False).logits
    answer_logits = logits[:, len(prompt_ids) - 1:, :]
    log_probs = answer_logits.log_softmax(dim=-1)
    chosen_log_probs = log_probs.gather(
        dim=-1, index=generated_ids.unsqueeze(-1)
    ).squeeze(-1)

    answer_log_probs = (chosen_log_probs * active_tokens).sum(dim=1)
    loss = -(advantages.detach() * answer_log_probs).mean()

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.transformer.h[-1].parameters(), 1.0)
    optimizer.step()
    return scores.tolist(), True

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--eval-size", type=int, default=20)
    parser.add_argument("--group-size", type=int, default=5)
    args = parser.parse_args()
    if args.warmup_steps < 0 or args.steps < 1 or args.eval_size < 1:
        parser.error("Use warmup-steps >= 0, steps >= 1, and eval-size >= 1.")
    if args.group_size < 2:
        parser.error("Use group-size >= 2 so answers can be compared.")

    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_CHECKPOINT, local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_CHECKPOINT, local_files_only=True
    ).to(device)

    # Disable dropout so generation and log-probability scoring agree.
    # Gradients are still enabled inside warmup_step and rl_step.
    model.eval()
    model.requires_grad_(False)
    last_block = model.transformer.h[-1]
    last_block.requires_grad_(True)

    squad = load_dataset("rajpurkar/squad")
    train_data = squad["train"]
    validation_data = squad["validation"]

    rng = random.Random(SEED)
    train_size = args.warmup_steps + args.steps
    if train_size > len(train_data) or args.eval_size > len(validation_data):
        parser.error("Requested sample count exceeds the available dataset.")
    train_ids = rng.sample(range(len(train_data)), train_size)
    eval_rng = random.Random(SEED + 1)
    eval_ids = eval_rng.sample(range(len(validation_data)), args.eval_size)
    eval_examples = [validation_data[index] for index in eval_ids]

    # 1. Evaluate the original Module 9 checkpoint.
    evaluate(model, tokenizer, eval_examples, "Before training")

    # 2a. Optional supervised warm-up using training examples only.
    if args.warmup_steps:
        warmup_optimizer = torch.optim.AdamW(last_block.parameters(), lr=5e-5)
        for index in train_ids[:args.warmup_steps]:
            warmup_step(model, tokenizer, warmup_optimizer, train_data[index])
        del warmup_optimizer
        evaluate(model, tokenizer, eval_examples, "After warm-up / Before RL")

    # 2b. RL post-training on answers sampled by the model itself.
    rl_optimizer = torch.optim.AdamW(last_block.parameters(), lr=2e-5)
    updates = 0
    for step, index in enumerate(train_ids[args.warmup_steps:], start=1):
        scores, updated = rl_step(
            model, tokenizer, rl_optimizer, train_data[index], args.group_size
        )
        updates += int(updated)
        print(f"RL step {step}/{args.steps}: rewards={scores}, updated={updated}")

    print(f"\nActual RL updates: {updates}/{args.steps}")

    # 3. Evaluate again using the SAME questions and greedy decoding.
    evaluate(model, tokenizer, eval_examples, "After RL")

    if updates == 0:
        print("No RL update occurred. Skipping checkpoint export.")
        return

    checkpoint_root = ROOT / "checkpoints_assignment5_rl"
    checkpoint_root.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=checkpoint_root) as staging_dir:
        staged_checkpoint = Path(staging_dir) / "checkpoint"
        model.save_pretrained(staged_checkpoint)
        tokenizer.save_pretrained(staged_checkpoint)

        prefix = checkpoint_root.name + "_"
        existing_numbers = [
            int(match.group(1))
            for entry in checkpoint_root.iterdir()
            if (match := re.fullmatch(re.escape(prefix) + r"([0-9]+)", entry.name))
        ]
        number = max(existing_numbers, default=0) + 1
        while True:
            checkpoint_dir = checkpoint_root / f"{prefix}{number}"
            try:
                staged_checkpoint.rename(checkpoint_dir)
                break
            except OSError:
                # Another training run may have just published this number.
                if not checkpoint_dir.exists():
                    raise
                number += 1
    print(f"Saved RL checkpoint to: {checkpoint_dir}")

if __name__ == "__main__":
    main()