"""Abstract base class for RL toy tasks."""

from abc import ABC, abstractmethod
from datasets import Dataset


class RLTask(ABC):
    """A toy RL task: builds a dataset, formats prompts, and computes rewards.

    Subclasses must implement:
        build_dataset(): returns a `datasets.Dataset` with at least an "answer" column.
        make_prompt(row): turns a row into the prompt string sent to the model.
        reward(completion, row): scalar reward for a model completion given the row.
    """

    @abstractmethod
    def build_dataset(self) -> Dataset:
        ...

    @abstractmethod
    def make_prompt(self, row: dict) -> str:
        ...

    @abstractmethod
    def reward(self, completion: str, row: dict) -> float:
        ...
