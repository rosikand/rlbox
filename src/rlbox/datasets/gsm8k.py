"""GSM8K grade school math word problems (Cobbe et al., 2021)."""

import re
from datasets import Dataset, load_dataset

from .base import RLTask


_BOXED_PROMPT = (
    "Solve the problem. Return only the final answer in the form \\boxed{{number}}.\n\n"
    "Problem: {question}"
)

_COT_PROMPT = (
    "Please reason step by step, and put your final answer "
    "within \\boxed{{}}.\n\n"
    "Problem: {question}"
)


def _normalize_number(s: str) -> str:
    """Strip commas, whitespace, currency signs, and trailing periods.

    So '1,234.' == '1234' and '$42' == '42'.
    """
    return s.replace(",", "").replace("$", "").strip().rstrip(".")


def _extract_gold(answer_field: str) -> str:
    """GSM8K stores gold as '...rationale...\\n#### 42'."""
    match = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", answer_field)
    if not match:
        raise ValueError(
            f"No gold answer marker (####) found in answer field: {answer_field!r}"
        )
    return _normalize_number(match.group(1))


class GSM8KTask(RLTask):
    """OpenAI's GSM8K grade school math word problems.

    Args:
        split: "train" (~7.5k problems) or "test" (~1.3k problems).
        n: optional cap; if provided, takes the first n problems
            (after shuffling, if `shuffle=True`).
        prompt_style: "cot" (default, recommended for word problems) or "boxed".
        seed: used only if `shuffle=True`.
        shuffle: whether to shuffle before truncating to `n`.

    Each row exposes:
        question: the original GSM8K question
        answer: the parsed final-answer number, normalized to a plain string
        rationale: the original step-by-step reference solution
    """

    def __init__(
        self,
        split: str = "train",
        n: int | None = None,
        prompt_style: str = "cot",
        seed: int | None = None,
        shuffle: bool = False,
    ):
        if prompt_style not in {"boxed", "cot"}:
            raise ValueError(
                f"Unknown prompt_style {prompt_style!r}; expected 'boxed' or 'cot'."
            )
        if split not in {"train", "test"}:
            raise ValueError(f"split must be 'train' or 'test', got {split!r}.")

        self.split = split
        self.n = n
        self.prompt_style = prompt_style
        self.seed = seed
        self.shuffle = shuffle

    def build_dataset(self) -> Dataset:
        ds = load_dataset("openai/gsm8k", "main", split=self.split)

        ds = ds.map(
            lambda row: {
                "question": row["question"],
                "answer": _extract_gold(row["answer"]),
                "rationale": row["answer"],
            }
        )

        if self.shuffle:
            ds = ds.shuffle(seed=self.seed)

        if self.n is not None:
            ds = ds.select(range(min(self.n, len(ds))))

        return ds

    def make_prompt(self, row: dict) -> str:
        templates = {"boxed": _BOXED_PROMPT, "cot": _COT_PROMPT}
        return templates[self.prompt_style].format(question=row["question"])

    def extract_answer(self, text: str) -> str | None:
        """Pull the predicted final number out of a completion.

        Strategy: prefer the last `\\boxed{...}` group; fall back to the last
        number in the whole completion. Handles things like '\\boxed{42 apples}'
        and '\\boxed{1,234}'.
        """
        boxed_matches = re.findall(r"\\boxed\{([^{}]+)\}", text)
        if boxed_matches:
            nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", boxed_matches[-1])
            if nums:
                return _normalize_number(nums[-1])

        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
        if nums:
            return _normalize_number(nums[-1])
        return None

    extract_boxed_answer = extract_answer

    def reward(self, completion: str, row: dict) -> float:
        pred = self.extract_answer(completion)
        if pred is None:
            return 0.0
        return 1.0 if pred == _normalize_number(row["answer"]) else 0.0
