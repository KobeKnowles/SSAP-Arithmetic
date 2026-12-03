"""The 13x13 agents' traces.

At L = 6 to 8 the 13x13 view needs a walk that no demonstration of its formation range contains,
and the agents' actions show whether they move. Each counted 13x13 agent of the launch file's
ledger whose output is here, and which has no traces yet, is run again on its longer-length test
set (every problem of it is at L = 6 to 8) as its own test ran: its model rebuilt from the run's
`model` document and restored from its last checkpoint, the set loaded from the run's part under
its condition, logged in its access log, and the run's longer-length test run with the trace
measurements added (`opening_walk`, `later_moves`, `arm_dx_min`, `arm_dx_max`,
evaluate/measurements.py). Acting is deterministic, so each trace is the tested attempt; the
check compares solved or unsolved with the run's own `results/final-longer-length` on every
problem and lists the ones that differ, for instance from a run on another device type than its
test's.

    traces("configs/redesign/launch.yaml")   # the ids traced, in start order

Each run's traces are saved as `results/final-traces-13x13` (no `instances`, so `collect` keeps
it whole): each problem's trace, the device it ran on and its test's, the mismatches, and the
summary by L, correct and incorrect apart (`summary`). The per-run records read the summary and
the mismatches as later fields; the redesign's report pools them over the agents (`pooled`).
"""

import asyncio
import dataclasses
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ssapling.core import load_config, load_named, validate_settings
from ssapling.evaluate import assessments
from ssapling.train import derive_seed

from ssap_arithmetic.data.access import AccessLog
from ssap_arithmetic.data.collections import load
from ssap_arithmetic.evidence.launchfile import load_launch_file
from ssap_arithmetic.evidence.ledger import entries
from ssap_arithmetic.models.checkpoints import MODEL, checkpoints, is_run, model_state, opened
from ssap_arithmetic.study.run import RunSettings, _gpu, _operation, _resources, register_components
from ssap_arithmetic.tasks import load_task

__all__ = ["CHECKED", "RESULT", "VIEW", "pooled", "summary", "traces"]

RESULT = "final-traces-13x13"
CHECKED = "mismatches"
VIEW = "13x13"
FINAL = "longer-length"  # the final whose settings, collection and own result the traces take
TRACED = ("opening_walk", "later_moves", "arm_dx_min", "arm_dx_max", "submitted", "exact")
_DONE = ("completed", "phase_budget")


def traces(launch_file: str | Path) -> list[str]:
    """Trace each counted 13x13 agent here once (module docstring); the ids traced, in start
    order.

    Raises:
        ConfigError: The launch file or its run settings are malformed.
    """
    launch = load_launch_file(launch_file)
    given = launch.settings
    settings = validate_settings(
        RunSettings, load_config(Path(given)) if isinstance(given, str) else given
    )
    register_components()
    spec = load_config(Path(settings.specification))
    final = load_config(Path(settings.finals[FINAL]))[FINAL]
    traced = {**final, "measurements": list(dict.fromkeys([*final["measurements"], *TRACED]))}
    done = []
    for entry in entries(Path(launch.ledger)):
        levels, output = entry["configuration"], Path(launch.outputs) / entry["id"]
        if (
            entry["status"] not in _DONE
            or entry["invalidation"] is not None
            or levels.get("view") != VIEW
            or not is_run(output)
            or f"results/{RESULT}" in opened(output).document_names()
        ):
            continue
        made, device = _run(entry, output, Path(settings.collections), settings.part, spec, traced)
        store = opened(output)
        own = store.load_document(f"results/final-{FINAL}")
        store.save_document(f"results/{RESULT}", _document(made, own, device, entry))
        done.append(entry["id"])
    return done


def summary(found: Iterable[Mapping[str, Any]]) -> dict[int, dict[str, dict[str, Any]]]:
    """The traces by L, correct and incorrect apart: how many there are, how many walked (an
    opening walk of at least one cell), the walks and later moves found, and the arm's least and
    greatest x-offset (None without a MoveArm)."""
    grouped: dict[int, dict[str, list[Mapping[str, Any]]]] = {}
    for trace in found:
        side = "correct" if trace["correct"] else "incorrect"
        grouped.setdefault(trace["L"], {"correct": [], "incorrect": []})[side].append(trace)
    return {
        length: {side: _summarised(held) for side, held in sides.items()}
        for length, sides in sorted(grouped.items())
    }


def pooled(summaries: Sequence[Mapping[Any, Any]]) -> dict[int, dict[str, dict[str, Any]]]:
    """Several agents' summaries (`summary`, its lengths keyed as JSON keeps them) pooled: the
    counts added, the walks and later moves found joined, the arm's extremes over all."""
    made: dict[int, dict[str, dict[str, Any]]] = {}
    for each in summaries:
        for length, sides in each.items():
            held = made.setdefault(int(length), {})
            for side, part in sides.items():
                into = held.setdefault(side, {"n": 0, "walked": 0, "walks": [], "later": [],
                                              "arm": None})  # fmt: skip
                into["n"] += part["n"]
                into["walked"] += part["walked"]
                into["walks"] = sorted({*into["walks"], *part["walks"]})
                into["later"] = sorted({*into["later"], *part["later"]})
                into["arm"] = _extremes([into["arm"], part["arm"]])
    return dict(sorted(made.items()))


def _run(
    entry: Mapping[str, Any],
    output: Path,
    root: Path,
    part: str,
    spec: Any,
    given: Mapping[str, Any],
) -> tuple[dict[str, Any], str]:
    """The entry's agent run again on its part's longer-length set with the trace measurements
    (as `test-main-agents` runs one); the results, as saved, and the device it ran on."""
    levels = entry["configuration"]
    _, where = _operation(spec, levels["operation"])
    task = load_task(where)
    document = opened(output).load_document(MODEL)
    model = load_named(document["model"], "model")(document["settings"])
    model.restore_state(model_state(output, checkpoints(output)[0]))
    label = (
        f"{levels['operation']} {levels['protocol']} {levels['utterances']} {levels['view']} "
        f"run {entry['run']}: the 13x13 traces"
    )
    loaded = load(
        root,
        part,
        task.name,
        task,
        f"{levels['view']} {levels['utterances']}",
        purpose="evaluation",
        log=AccessLog(output / "access.jsonl"),
        label=label,
        collections=given["collections"],
    )
    assessment = assessments.create("workspace", given, collections=loaded, task=task)
    seed = derive_seed(entry["seed"], f"assessment-{RESULT}")
    made = asyncio.run(assessment.run(model, run_id=RESULT, seed=seed))
    device = _resources(_gpu(model), 0.0)["device"]
    return dataclasses.asdict(made), str(device)


def _document(
    made: Mapping[str, Any], own: Mapping[str, Any], device: str, entry: Mapping[str, Any]
) -> dict[str, Any]:
    """The traces' document (module docstring), checked against the run's own result."""
    assessed = {i["instance_id"]: i["values"]["exact"]["value"] for i in own["instances"]}
    found, mismatches = [], []
    for instance in made["instances"]:
        values = {name: _value(instance["values"][name]) for name in TRACED}
        identity = instance["instance_id"]
        if assessed.get(identity) != values["exact"]:
            mismatches.append(identity)
        found.append({
            "id": identity,
            "L": max(instance["descriptors"]["lengths"]),
            "walk": values["opening_walk"],
            "later": values["later_moves"],
            "arm_min": values["arm_dx_min"],
            "arm_max": values["arm_dx_max"],
            "submitted": bool(values["submitted"]),
            "correct": values["exact"] == 1,
        })  # fmt: skip
    resources = entry.get("resources") or {}
    return {
        "run_id": RESULT,
        "device": device,
        "assessed_on": resources.get("device"),
        CHECKED: mismatches,
        "traces": found,
        "by_length": {str(length): held for length, held in summary(found).items()},
    }


def _value(measured: Mapping[str, Any]) -> Any:
    return measured["value"] if measured["status"] == "available" else None


def _summarised(held: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "n": len(held),
        "walked": sum(trace["walk"] >= 1 for trace in held),
        "walks": sorted({trace["walk"] for trace in held}),
        "later": sorted({trace["later"] for trace in held}),
        "arm": _extremes([[t["arm_min"], t["arm_max"]] for t in held]),
    }


def _extremes(spans: Iterable[Sequence[int | None] | None]) -> list[int] | None:
    lows = [span[0] for span in spans if span is not None and span[0] is not None]
    highs = [span[1] for span in spans if span is not None and span[1] is not None]
    return [min(lows), max(highs)] if lows else None
