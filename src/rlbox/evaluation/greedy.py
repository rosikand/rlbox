"""Greedy-decoding evaluation utilities for RLTasks."""

import re
from typing import Iterable

import torch
from tqdm.auto import tqdm

from ..datasets.base import RLTask


def _extract_last_number(text: str) -> str | None:
    nums = re.findall(r"-?\d+", text)
    return nums[-1] if nums else None


def evaluate(
    model,
    tokenizer,
    task: RLTask,
    dataset,
    n: int = 100,
    max_new_tokens: int = 128,
) -> dict:
    """Greedy-decode `n` examples and report a few useful metrics.

    Returns a dict with:
        n, max_new_tokens
        overall_accuracy: reward-fn accuracy as defined by the task
        format_rate: fraction of completions where the task could parse an answer
        accuracy_given_format: accuracy conditioned on a parseable answer
        last_number_accuracy: a softer metric, last integer in the completion
        avg_gen_tokens: mean number of generated tokens
        truncation_rate: fraction of completions that hit max_new_tokens
    """
    eval_ds = dataset.select(range(min(n, len(dataset))))

    correct = 0
    parsed_count = 0
    parsed_correct = 0
    lastnum_correct = 0
    total_gen_tokens = 0
    truncated_count = 0

    model.eval()

    for row in tqdm(eval_ds, desc=f"Eval @ {max_new_tokens}"):
        prompt = task.make_prompt(row)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        prompt_len = inputs["input_ids"].shape[-1]
        gen_ids = outputs[0][prompt_len:]
        gen_len = gen_ids.shape[-1]
        completion = tokenizer.decode(gen_ids, skip_special_tokens=True)

        total_gen_tokens += gen_len
        if gen_len >= max_new_tokens:
            truncated_count += 1

        # task-defined reward
        r = task.reward(completion, row)
        correct += r

        # diagnostic: whether the task could parse an answer at all
        extractor = getattr(task, "extract_answer", None)
        if extractor is not None:
            pred = extractor(completion)
            if pred is not None:
                parsed_count += 1
                if pred == row["answer"]:
                    parsed_correct += 1

        if _extract_last_number(completion) == row["answer"]:
            lastnum_correct += 1

    total = len(eval_ds)
    return {
        "n": total,
        "max_new_tokens": max_new_tokens,
        "overall_accuracy": correct / total,
        "format_rate": parsed_count / total,
        "accuracy_given_format": (
            parsed_correct / parsed_count if parsed_count else 0.0
        ),
        "last_number_accuracy": lastnum_correct / total,
        "avg_gen_tokens": total_gen_tokens / total,
        "truncation_rate": truncated_count / total,
    }


def eval_suite(
    model,
    tokenizer,
    task: RLTask,
    dataset,
    n: int = 100,
    token_caps: Iterable[int] = (64, 128, 256),
) -> list[dict]:
    """Run `evaluate` at several `max_new_tokens` budgets."""
    return [
        evaluate(model, tokenizer, task, dataset, n=n, max_new_tokens=cap)
        for cap in token_caps
    ]
