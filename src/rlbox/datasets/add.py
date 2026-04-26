"""Addition task with optional boxed-answer format."""

import random
import re
from datasets import Dataset

from .base import RLTask


_BOXED_PROMPT = (
    "Compute the answer. Do not explain.\n"
    "Return only the final answer in the form \\boxed{{number}}.\n\n"
    "Problem: {question}"
)

_COT_PROMPT = (
    "Please reason step by step, and put your final answer "
    "within \\boxed{{}}.\n\n"
    "Problem: {question}"
)

_SIMPLE_PROMPT = "{question} Answer with only the number."


class AdditionTask(RLTask):
    """Random addition problems.

    Args:
        n: number of examples in the dataset.
        min_val, max_val: inclusive range for each operand.
        prompt_style: one of {"boxed", "cot", "simple"}.
        seed: optional seed for reproducibility.
    """

    def __init__(
        self,
        n: int = 100,
        min_val: int = 1,
        max_val: int = 50,
        prompt_style: str = "boxed",
        seed: int | None = None,
    ):
        if prompt_style not in {"boxed", "cot", "simple"}:
            raise ValueError(
                f"Unknown prompt_style {prompt_style!r}; expected boxed, cot, or simple."
            )
        self.n = n
        self.min_val = min_val
        self.max_val = max_val
        self.prompt_style = prompt_style
        self.seed = seed

    def build_dataset(self) -> Dataset:
        rng = random.Random(self.seed)
        rows = []
        for _ in range(self.n):
            a = rng.randint(self.min_val, self.max_val)
            b = rng.randint(self.min_val, self.max_val)
            rows.append({
                "question": f"What is {a} + {b}?",
                "answer": str(a + b),
            })
        return Dataset.from_list(rows)

    def make_prompt(self, row: dict) -> str:
        templates = {
            "boxed": _BOXED_PROMPT,
            "cot": _COT_PROMPT,
            "simple": _SIMPLE_PROMPT,
        }
        return templates[self.prompt_style].format(question=row["question"])

    def extract_answer(self, text: str) -> str | None:
        """Pull the predicted answer out of a completion."""
        if self.prompt_style == "simple":
            match = re.search(r"-?\d+", text)
            return match.group(0) if match else None
        # boxed and cot both use \boxed{...}
        match = re.search(r"\\boxed\{([^{}]+)\}", text)
        return match.group(1).strip() if match else None

    # alias kept for compatibility with the original notebook code
    extract_boxed_answer = extract_answer

    def reward(self, completion: str, row: dict) -> float:
        pred = self.extract_answer(completion)
        return 1.0 if pred == row["answer"] else 0.0
