"""Toy RL datasets and tasks.

Submodules:
    add: AdditionTask
    multiply: MultiplicationTask
    gsm8k: GSM8KTask

Re-exported here for convenience:
    RLTask, AdditionTask, MultiplicationTask, GSM8KTask
"""

from . import add, multiply, gsm8k
from .base import RLTask
from .add import AdditionTask
from .multiply import MultiplicationTask
from .gsm8k import GSM8KTask

__all__ = [
    "RLTask",
    "AdditionTask",
    "MultiplicationTask",
    "GSM8KTask",
    "add",
    "multiply",
    "gsm8k",
]