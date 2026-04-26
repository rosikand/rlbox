# `rlbox`

Tiny, dependency-light toy RL data tasks for sandboxing GRPO and friends. Each task knows how to (1) build a `datasets.Dataset`, (2) format prompts, and (3) score completions.

Each dataset should inherit from the base class and write `build_dataset`, `make_prompt`, and `reward`. 

We also add support to integrate with TRL trainers. 

## Install

Local:

```bash
pip install -e .             # core only (just `datasets`)
pip install -e .[trl]        # + trl/transformers/torch for GRPO training
pip install -e .[eval]       # + torch/transformers/tqdm for greedy eval
```

From Github: 

```bash
pip install git+https://github.com/rosikand/rlbox.git
```

## Layout

```
rlbox/
├── datasets/
│   ├── base.py        RLTask
│   ├── add.py         AdditionTask
│   └── multiply.py    MultiplicationTask
├── adapters/
│   └── trl.py         TRLTaskAdapter
└── evaluation/
    └── greedy.py      evaluate, eval_suite
```

## Usage

```python
from rlbox.datasets import add, multiply, RLTask
# or:
from rlbox.datasets import AdditionTask, MultiplicationTask, RLTask

task = add.AdditionTask(n=512, min_val=1000, max_val=9999, prompt_style="boxed")
ds = task.build_dataset()

row = ds[0]
prompt = task.make_prompt(row)
reward = task.reward("the answer is \\boxed{42}", row)
```

`prompt_style` is one of:

- `"boxed"` (default): `Return only the final answer in the form \boxed{number}.`
- `"cot"`: chain-of-thought prompt, answer in `\boxed{}`.
- `"simple"`: `Answer with only the number.`, parsed with the first integer found.


### GSM8K

```python
from rlbox.datasets import GSM8KTask

train = GSM8KTask(split="train", prompt_style="cot")
test  = GSM8KTask(split="test",  prompt_style="cot", n=200)

ds = test.build_dataset()
# columns: question, answer (parsed final number), rationale (original ####-style solution)
```

Defaults to `"cot"` since GSM8K problems require multi-step reasoning. Answer parsing prefers the last `\boxed{...}` group, falls back to the last number in the completion, and normalizes commas/`$`/trailing periods so `1,234` matches `1234`.


## With TRL's GRPOTrainer

```python
from trl import GRPOTrainer
from rlbox.datasets import AdditionTask
from rlbox.adapters import TRLTaskAdapter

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
trainer.train()
```

## Greedy eval

```python
from rlbox.evaluation import evaluate, eval_suite

stats = evaluate(model, tokenizer, task, ds, n=100, max_new_tokens=128)
# {'overall_accuracy': 0.42, 'format_rate': 0.91, 'avg_gen_tokens': 73.4, ...}

results = eval_suite(model, tokenizer, task, ds, n=100, token_caps=(64, 128, 256))
```

## Adding a new task

```python
from rlbox.datasets import RLTask
from datasets import Dataset

class SubtractionTask(RLTask):
    def __init__(self, n=100):
        self.n = n

    def build_dataset(self):
        ...

    def make_prompt(self, row):
        ...

    def reward(self, completion, row):
        ...
```
