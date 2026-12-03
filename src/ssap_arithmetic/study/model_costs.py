"""The model costs: for each configuration and operation, the short-term memory's span in steps,
the model's parameter count and its floating-point operations per step, counted over one training
batch.

    uv run python -m ssap_arithmetic.study.model_costs configs/baseline/launch.yaml

No run records these, so they are computed here from the launch file's own settings, without
training a run. The model is built on the CPU whatever device the settings name: on a GPU it
trains from captured CUDA graphs, whose operations the counter can't see. For run 1 of each
configuration and operation:

- **the parts** are the run's own (`PaperRun.parts`): its model, training stream, collator and
  curriculum, built in a temporary folder, so nothing is written to the launch's folders;
- **parameters**: the model's trainable parameters;
- **operations**: the curriculum's first decision, a training call, is run as the run would run
  it, with a model that learns the first batch under PyTorch's `FlopCounterMode` and then
  refuses, which ends the stage. So the batch is the one the run's first update learns from, and
  the count is one update's forward and backward pass. Only a sample of 4 of the batch's windows
  is learned under the counter (`sample`), and each of them alone, collated as a batch of one, so
  none is padded (`alone`). Collated together, the windows would be padded to the longest, and
  the padding's operations counted but not its steps. `operations_per_step` is the sample's
  operations over its own processed steps (`counted_steps`), and the batch's operations are that
  times the batch's steps: at the paper's sizes a sample of 62 steps gives what one of 160 does.
  `FlopCounterMode` counts matrix products and convolutions, a multiplication and an addition as
  two operations (PyTorch 2.14's; a test holds it); element-wise operations, normalisations and
  the optimiser's step are not counted;
- **span**: the teacher demonstrates the in-range test set's uniform sample under the
  configuration's condition, and `models.torch.agent.span` gives each step's span: the mean,
  least and greatest over the steps at which the memory is full.
"""

import argparse
import asyncio
import json
import statistics
import sys
import tempfile
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from ssapling.core import load_config, load_named
from ssapling.train import RunContext, stages

from ssap_arithmetic.data.access import AccessLog
from ssap_arithmetic.data.collections import load
from ssap_arithmetic.data.demonstrations import live
from ssap_arithmetic.evidence.design import Run, load_design
from ssap_arithmetic.evidence.launchfile import load_launch_file
from ssap_arithmetic.models.training_view import training_items
from ssap_arithmetic.tasks import load_task

from .run import PaperRun

__all__ = ["alone", "counted", "main", "model_costs", "sample"]

RANGE = "in-range"  # the collection the span is measured on
UNIFORM = "uniform"
OUT = "outputs/analysis/model-costs.json"
WINDOWS = 4  # the batch's windows counted


def counted(call: Callable[[], Any]) -> tuple[Any, int]:
    """`call`'s result and the floating-point operations it took, as PyTorch's
    `FlopCounterMode` counts them (module docstring): a 3 x 4 by 4 x 5 product is 120."""
    from torch.utils.flop_counter import FlopCounterMode

    with FlopCounterMode(display=False) as counter:
        result = call()
    return result, int(counter.get_total_flops())


def alone(
    learn: Callable[[Any], Any],
    collator: Callable[[list[Sequence[Any]]], Any],
    windows: Sequence[Sequence[Any]],
) -> tuple[int, int]:
    """The operations of `learn`ing each of `windows` alone, collated by `collator` as a batch of
    one, so none is padded, and their steps."""
    operations = sum(counted(partial(learn, collator([window])))[1] for window in windows)
    return operations, sum(len(window) for window in windows)


def sample(windows: Sequence[Sequence[Any]], size: int) -> list[Sequence[Any]]:
    """`size` of a batch's `windows`: its first ones, the last of them swapped for the
    batch's first window of its longest length when none of them is that long, so a full-length
    window, whose gradient crosses chunks, is among those counted. The whole batch when it has
    no more than `size`."""
    if len(windows) <= size:
        return list(windows)
    chosen = list(windows[:size])
    longest = max(len(window) for window in windows)
    if max(len(window) for window in chosen) < longest:
        chosen[-1] = next(window for window in windows if len(window) == longest)
    return chosen


class _Sampled:
    """In the run's collator's place: a sample of each batch's windows, handed on uncollated,
    for `_FirstBatch` to collate one at a time; it notes the batch's windows and the sample's."""

    def __init__(self, size: int | None) -> None:
        self.size = size
        self.windows: tuple[int, int] | None = None

    def __call__(self, windows: Sequence[Sequence[Any]]) -> list[Sequence[Any]]:
        chosen = list(windows) if self.size is None else sample(windows, self.size)
        self.windows = (len(windows), len(chosen))
        return chosen


class _FirstBatch:
    """The run's model for one batch: it learns the first's sampled windows under the counter,
    each alone with the run's collator (`alone`), then refuses, as a model refuses a batch whose
    loss isn't finite, so the training stage ends at once."""

    def __init__(self, model: Any, collator: Any) -> None:
        self.model, self.collator = model, collator
        self.operations: int | None = None
        self.steps: int | None = None

    def learn(self, operation: str, **payload: Any) -> Any:
        def one(batch: Any) -> Any:
            return self.model.learn(operation, **{**payload, "batch": batch})

        self.operations, self.steps = alone(one, self.collator, payload["batch"])
        raise FloatingPointError("the model-cost table counts one batch")


def _row(
    run: PaperRun, planned: Run, sub_seeds: dict[str, int], windows: int | None
) -> dict[str, Any]:
    """One configuration and operation's row."""
    with tempfile.TemporaryDirectory() as folder:
        parts = run.parts(planned, sub_seeds, Path(folder) / "run")
        model = parts.components["model"]
        parameters = sum(p.numel() for p in model.network.parameters() if p.requires_grad)
        if "collator" not in parts.components:
            raise ValueError(f"{planned.configuration}: the run has no collator to sample")
        first = _FirstBatch(model, parts.components["collator"])
        sampled = _Sampled(windows)
        given = {**parts.components, "model": first, "collator": sampled}
        context = RunContext(given, seed=planned.seed)
        decision = parts.controller.curriculum.decide(context, None)
        if decision is None or decision["stage"] != "learn_from_windows":
            raise ValueError(
                f"{planned.configuration}: the first training decision is "
                f"{decision and decision['stage']!r}, and the model-cost table counts a "
                "learn_from_windows batch"
            )
        chosen = decision["settings"]
        context.counters["stages"] += 1
        stage: Any = stages.create(decision["stage"], chosen)
        asyncio.run(stage.run(context))
        steps = parts.components[chosen.get("ledger", "ledger")].costs()["total"]["trained_steps"]
        assert first.operations is not None  # the stage learned a batch
        assert first.steps  # of one or more steps
        assert sampled.windows is not None
        batch, counted_windows = sampled.windows
        operations = first.operations * steps / first.steps  # over real steps alone
        levels = planned.configuration
        task = load_task(chosen["task"])
        loaded = load(
            Path(run.settings.collections),
            "baseline",
            task.name,
            task,
            f"{levels['view']} {levels['utterances']}",
            purpose="evaluation",
            log=AccessLog(Path(folder) / "access.jsonl"),
            label="model costs: the teacher's demonstrations",
            collections=[RANGE],
        )
        problems = [
            drawn.instance.inputs
            for drawn in loaded.get(RANGE, purpose="evaluation")
            if drawn.instance.descriptors.get("group") == UNIFORM
        ]
    from ssap_arithmetic.models.torch.agent.span import entered, spans

    size = model.settings.stm_context
    found: list[int] = []
    total = 0
    demonstrations = live(
        problems,
        task=chosen["task"],
        condition=chosen["condition"],
        teacher=chosen["teacher"],
        workers=chosen.get("workers", 0),
        then=training_items,
    )
    for items in demonstrations:
        total += len(items)
        found += [span for span in spans(entered(items), size=size) if span is not None]
    return {
        "configuration": dict(levels),
        "operation": levels["operation"],
        "parameters": parameters,
        "batch": {
            "steps": steps,
            "windows": batch,
            "counted_windows": counted_windows,
            "counted_steps": first.steps,
            "counted_operations": first.operations,
            "operations": operations,
        },
        "operations_per_step": first.operations / first.steps,
        "size": size,
        "span": {
            "mean": statistics.fmean(found) if found else None,
            "min": min(found, default=None),
            "max": max(found, default=None),
            "full_steps": len(found),
            "steps": total,
            "problems": len(problems),
        },
    }


def model_costs(launch_file: str | Path, *, windows: int | None = WINDOWS) -> list[dict[str, Any]]:
    """The table's rows (module docstring): run 1 of each configuration of the launch file's
    design, in design order, the operations counted on `windows` of the first batch's windows
    (None: all of them).

    Raises:
        ConfigError: The launch file or its settings are malformed.
        ValueError: The launch file's run isn't the paper's run function; or a configuration's
            first training decision isn't a windowed training call.
    """
    contents = load_launch_file(launch_file)
    given = contents.settings
    settings = dict(load_config(Path(given)) if isinstance(given, str) else given)
    model = dict(settings.get("model", {}))  # on the CPU: a GPU's captured graphs aren't counted
    settings["model"] = {**model, "settings": {**model.get("settings", {}), "device": "cpu"}}
    run = load_named(contents.run, "run function factory")(settings)
    if not isinstance(run, PaperRun):
        raise ValueError(f"{launch_file}: its run, {contents.run}, isn't the paper's run function")
    design = load_design(contents.design)
    return [
        _row(run, planned, design.sub_seeds(planned), windows)
        for planned in design.all_runs()
        if planned.run == 1
    ]


def main(argv: list[str] | None = None) -> int:
    """`python -m ssap_arithmetic.study.model_costs FILE [--out PATH]`."""
    parser = argparse.ArgumentParser(prog="python -m ssap_arithmetic.study.model_costs")
    parser.add_argument("file", help="the launch file, e.g. configs/baseline/launch.yaml")
    parser.add_argument("--out", default=OUT, help=f"where the rows are written ({OUT})")
    arguments = parser.parse_args(argv)
    rows = model_costs(arguments.file)
    out = Path(arguments.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    for row in rows:
        name = " ".join(row["configuration"].values())
        mean = row["span"]["mean"]
        span = "no step with a full memory" if mean is None else f"a span of {mean:.1f} steps"
        print(
            f"{name}: {row['parameters']:,} parameters, "
            f"{row['operations_per_step']:,.0f} operations per step, {span}"
        )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
