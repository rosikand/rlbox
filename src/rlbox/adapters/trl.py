"""Adapter that bridges an RLTask to TRL's GRPOTrainer interface."""

from datasets import Dataset

from ..datasets.base import RLTask


class TRLTaskAdapter:
    """Wraps an RLTask so it plugs straight into trl.GRPOTrainer.

    Usage:
        task = AdditionTask(n=512)
        adapter = TRLTaskAdapter(task)

        train_dataset = adapter.make_dataset(task.build_dataset())
        trainer = GRPOTrainer(
            model=model,
            processing_class=tokenizer,
            args=args,
            train_dataset=train_dataset,
            reward_funcs=adapter.reward_func,
        )
    """

    def __init__(self, task: RLTask):
        self.task = task

    def make_dataset(self, dataset: Dataset) -> Dataset:
        """Convert raw rows into TRL conversational format with prompt + answer."""

        def to_trl_format(row):
            return {
                "prompt": [
                    {"role": "user", "content": self.task.make_prompt(row)}
                ],
                "answer": row["answer"],
            }

        trl_ds = dataset.map(to_trl_format)
        keep = {"prompt", "answer"}
        drop = [c for c in trl_ds.column_names if c not in keep]
        return trl_ds.remove_columns(drop)

    def reward_func(self, completions, answer, **kwargs):
        """Reward function with the signature TRL's GRPOTrainer expects."""
        rewards = []
        for completion, gold in zip(completions, answer):
            text = (
                completion[0]["content"]
                if isinstance(completion, list)
                else completion
            )
            rewards.append(self.task.reward(text, {"answer": gold}))
        return rewards
