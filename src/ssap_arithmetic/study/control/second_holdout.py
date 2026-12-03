"""The second holdout: its test, the training lengths, and its report.

The second holdout (`holdout-2`) holds addition and subtraction problems at L = 9 to 12, drawn as
the first holdout's were, with a new seed.

**The test.** `test_second_holdout(launch_file)` takes a launch file of the baseline, the redesign
or the control (its `design` one of theirs, else refused: the search's launch files have the
baseline's part too) and finds its round by its part (`ROUNDS`: baseline, the main configuration;
redesign, the 5x5 view; control, the 5x5 view at 3e-4 and the 9x9 view at 1e-4). Each counted
agent (`completed` or `phase_budget`, not invalidated) of those configurations, on an operation
the second holdout holds, whose output is here and has no `results/holdout-2`, is tested by the
holdout test's function (`study/holdout.py`), restored from the ledger entry's `checkpoint` (its
selected agent, as the control's `retest.assess`), on the second holdout under its condition for
`holdout-assessment`, logged, with `configs/shared/holdout.yaml`'s `holdout` settings (a step
limit of 1.5 times the teacher's steps, from the second holdout's teacher pass). The results,
`holdout-2`, keep in their provenance's `model` (SSAPling's model_info) the checkpoint, the
device and the seconds from the model's rebuild to the results. Run again, it tests none. The
agents are tested one at a time, so the seconds summed are GPU-hours.

**The training lengths.** `training_lengths(run_file)`: for a round's run settings, its training
bands built as the paper's run function builds them (the specification's formation range and
shortest problems, the run's `operand_digits`), and for each operation the largest L of any
band's cells and items. It confirms that no training problem had L > 5, so no training problem
can be one of the holdout's (L >= 9).

**The report.** `second_holdout_report(per_run, problems, rules, models)`, from the control's
analysis results (its per-run records hold the three rounds' rows, each with its round): four
groups, as the control's report names its cells (`GROUPS`): main, the 5x5 view at 1e-4, the 5x5
view at 3e-4 and the 9x9 view at 1e-4. A run's accuracy at L is `at_lengths` over its
`holdout-2` table's uniform-sample problems. Run k of every group is seed 100 + k, so the seeds
pair the 5x5 view at 3e-4 with main; a seed one has and the other lacks refuses the report, as
does a counted agent without its result.

- **The paired comparison** (`claim1`), per operation and L = 9 to 12: 5x5 view at 3e-4 - main
  over the seed pairs, both means (`a`, `a_mean`: the 5x5 view at 3e-4's), the mean difference
  with its 95 % t-interval, t and df; `reason` "below δ" when its mean accuracy is below
  δ = 0.05.
- **The level test** (`claim2`), per operation and L: the 5x5 view at 3e-4's mean accuracy with
  its uncut 95 % t-interval, holding when the lower end lies above the level less δ
  (`passes(low - level, δ)`: at the boundary it doesn't), the level 0.85 on addition and 0.70 on
  subtraction; the scope, the lengths before the first that fails ("no length" when L = 9 fails).
- Accuracy at each L for the four groups (mean, 95 % t-interval cut to 0 and 1, n); each
  structural family against its uniform-sample complement for the two 5x5 views (`families` and
  its δ rule, as the rules' `structures` row); GPU-hours by group and device from the results'
  model information.

`second_holdout_analyse()` reads the control's analysis results and each agent's model
information from its collected `results/holdout-2`, adds each round's training lengths and the
separation check run again on the stored part, and writes `second-holdout.json` and
`second-holdout.md` in the results' `report/` (`write_second_holdout`).
"""

import dataclasses
import itertools
import json
import math
import statistics
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ssapling.core import load_config, validate_settings
from ssapling.data import RecordStore
from ssapling.evaluate import save_results

from ssap_arithmetic.data.holdout import separation
from ssap_arithmetic.evaluate.uncertainty import paired, runs
from ssap_arithmetic.evidence.launchfile import load_launch_file
from ssap_arithmetic.evidence.ledger import entries
from ssap_arithmetic.evidence.measures import at_lengths, families
from ssap_arithmetic.evidence.results import load_analysis
from ssap_arithmetic.evidence.rules import Rules, decide, load_rules, passes, summary
from ssap_arithmetic.models.checkpoints import is_run, opened
from ssap_arithmetic.study.control.report import (
    CELLS,
    CONTROL_5X5,
    REDESIGN_5X5,
    _between,
    _header,
    _number,
    _rows,
)
from ssap_arithmetic.study.holdout import HOLDOUT, _assessed
from ssap_arithmetic.study.run import RunSettings, _bands, _gpu, _resources, register_components
from ssap_arithmetic.study.sets.expand import expand, load_specification, training_bands
from ssap_arithmetic.tasks import load_task

__all__ = [
    "PART",
    "RESULT",
    "ROUNDS",
    "second_holdout_analyse",
    "second_holdout_report",
    "test_second_holdout",
    "training_lengths",
    "write_second_holdout",
]

PART = "holdout-2"
RESULT = "holdout-2"
CONFIGS = Path("configs")
DESIGNS = {
    CONFIGS / "baseline" / "design.yaml",
    CONFIGS / "redesign" / "design.yaml",
    CONFIGS / "control" / "design.yaml",
}
ROUNDS = {"baseline": ("main",), "redesign": ("5x5 view",), "control": ("5x5 view", "main")}
RULES = CONFIGS / "baseline" / "rules.yaml"
_DONE = ("completed", "phase_budget")  # the launcher's done; the records count these uninvalidated
# The report
GROUPS = tuple(CELLS)  # the control report's cells: main, the redesign's 5x5 view, the control's
FAMILIES = (CONTROL_5X5, REDESIGN_5X5)  # the groups whose families are reported
OPERATIONS = ("addition", "subtraction")
LENGTHS = (9, 10, 11, 12)
LEVELS = {"addition": 0.85, "subtraction": 0.70}  # the level test's levels
DELTA = 0.05  # δ, for both tests
_ROUNDING = 1e-9  # as the paper's rules: far below a real difference, above float error
LEGEND = (  # the groups, for the Markdown
    "main: the baseline's main configuration (9x9 view, 3e-4); 5x5 view at 1e-4: the redesign's "
    "5x5 view; 5x5 view at 3e-4 and 9x9 view at 1e-4: the control's"
)
ANALYSIS = CONFIGS / "control" / "analysis.yaml"
RUN_FILES = {
    "baseline": CONFIGS / "baseline" / "run.yaml",
    "redesign": CONFIGS / "redesign" / "run.yaml",
    "control": CONFIGS / "control" / "run.yaml",
}
COLLECTIONS = Path("data")
SPECIFICATION = COLLECTIONS / "specifications" / "holdout-2.yaml"


def test_second_holdout(launch_file: str | Path) -> list[str]:
    """Test each counted agent of the launch file's round here on the second holdout (module
    docstring); the ids tested, in start order.

    Raises:
        ValueError: The launch file's design isn't one of the three rounds'; or a counted
            agent's recorded checkpoint isn't in its output (`model_state`, naming the run),
            which stops the agents after it in start order.
        ConfigError: The launch file or its run settings are malformed.
    """
    launch = load_launch_file(launch_file)
    if Path(launch.design).resolve() not in {design.resolve() for design in DESIGNS}:
        raise ValueError(
            f"{launch.design} isn't the design of the baseline, the redesign or the control: the "
            "second holdout tests only their agents"
        )
    given = launch.settings
    settings = validate_settings(
        RunSettings, load_config(Path(given)) if isinstance(given, str) else given
    )
    register_components()
    spec = load_config(Path(settings.specification))
    outer = load_config(HOLDOUT)["holdout"]
    rules = load_rules(RULES)
    wanted = [rules.levels(name) for name in ROUNDS.get(settings.part, ())]
    manifest = Path(settings.collections) / PART / "manifest.json"
    held = json.loads(manifest.read_text(encoding="utf-8"))["tasks"]
    done = []
    for entry in entries(Path(launch.ledger)):
        output = Path(launch.outputs) / entry["id"]
        levels = entry["configuration"]
        if (
            entry["status"] not in _DONE
            or entry["invalidation"] is not None
            or levels["operation"] not in held
            or not any(all(levels.get(f) == v for f, v in w.items()) for w in wanted)
            or not is_run(output)
            or f"results/{RESULT}" in opened(output).document_names()
        ):
            continue
        began = time.perf_counter()
        found, model = _assessed(entry, output, settings, spec, outer, part=PART,
                                 checkpoint=entry["checkpoint"], result=RESULT)  # fmt: skip
        seconds = time.perf_counter() - began
        device = str(_resources(_gpu(model), 0.0)["device"])
        del model  # freed before the next agent's is built
        model_info = {"checkpoint": entry["checkpoint"], "device": device, "seconds": seconds}
        provenance = {**found.provenance, "model": model_info}
        save_results(opened(output), dataclasses.replace(found, provenance=provenance))
        done.append(entry["id"])
    return done


def training_lengths(run_file: str | Path) -> dict[str, int]:
    """Each operation's largest training L under the run settings at `run_file` (module
    docstring)."""
    settings = validate_settings(RunSettings, load_config(Path(run_file)))
    spec = load_config(Path(settings.specification))
    found = {}
    for symbol, where in spec["operations"].items():
        task = load_task(where)
        bands = _bands(training_bands(spec, symbol, task), settings.operand_digits)
        found[task.name] = max(_lengths(band) for band in bands.values())
    return found


def _lengths(band: Any) -> int:
    """The largest L of a band: of its cells' length pairs and its items' operands."""
    cells: Iterable[Any] = band.cells or ()
    items: Iterable[Any] = band.items or ()
    return max(
        [max(cell["lengths"]) for cell in cells]
        + [max(len(str(i.inputs["a"])), len(str(i.inputs["b"]))) for i in items],
        default=0,
    )


def second_holdout_report(
    per_run: Mapping[str, Any],
    problems: Mapping[str, Any],
    rules: Rules,
    models: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """The report's numbers (module docstring): `per_run` and `problems` as the control's
    analysis wrote them, `models` each tested agent's model information by id.

    Raises:
        ValueError: A counted agent of the four groups lacks its result, naming each; or the
            5x5 view at 3e-4 and main aren't paired on the same seeds, naming the unpaired ones.
    """
    tables = problems["runs"]
    rows = {
        group: {op: _rows(per_run, rules, *CELLS[group], op, counted=True) for op in OPERATIONS}
        for group in GROUPS
    }
    missing = [row["id"] for group in rows.values() for found in group.values() for row in found
               if RESULT not in tables.get(row["id"], {})]  # fmt: skip
    if missing:
        raise ValueError(
            f"no {RESULT} result for {', '.join(missing)}: test them (`test-second-holdout`), "
            "then `ssap-arithmetic records`; no report is made until every counted agent has its "
            "result"
        )
    for op in OPERATIONS:
        a, main = ({row["seed"] for row in rows[g][op]} for g in (CONTROL_5X5, "main"))
        if a != main:
            unpaired = ", ".join(str(seed) for seed in sorted(a ^ main))
            raise ValueError(
                f"{CONTROL_5X5} and main aren't paired on {op}: seed {unpaired} is in one only"
            )
    at = {
        group: {op: {row["seed"]: at_lengths(tables[row["id"]][RESULT], group=rules.group)
                     for row in found}
                for op, found in by_op.items()}
        for group, by_op in rows.items()
    }  # fmt: skip
    gpu: dict[str, dict[str, dict[str, Any]]] = {}
    for group, by_op in rows.items():
        gpu[group] = {}
        for row in (row for found in by_op.values() for row in found):
            model = models.get(row["id"], {})
            held = gpu[group].setdefault(model.get("device") or "unrecorded",
                                         {"agents": 0, "hours": 0.0})  # fmt: skip
            held["agents"] += 1
            held["hours"] += (model.get("seconds") or 0.0) / 3600
    return {
        "counts": {
            group: sum(len(found) for found in by_op.values()) for group, by_op in rows.items()
        },
        "claim1": _claim1(at),
        "claim2": {op: _claim2(at[CONTROL_5X5][op], LEVELS[op]) for op in OPERATIONS},
        "accuracy": {
            group: {
                op: {
                    length: summary([v[length] for v in by_seed.values()], (0.0, 1.0))
                    for length in LENGTHS
                }
                for op, by_seed in by_op.items()
            }
            for group, by_op in at.items()
        },
        "families": {
            group: {
                op: _families([tables[row["id"]][RESULT] for row in rows[group][op]], rules)
                for op in OPERATIONS
            }
            for group in FAMILIES
        },
        "gpu": gpu,
    }


def write_second_holdout(report: Mapping[str, Any], folder: str | Path) -> list[Path]:
    """Write `second-holdout.json` and `second-holdout.md` in `folder`; the paths written."""
    where = Path(folder)
    where.mkdir(parents=True, exist_ok=True)
    data, text = where / "second-holdout.json", where / "second-holdout.md"
    data.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    text.write_text(_markdown(report), encoding="utf-8")
    return [data, text]


def second_holdout_analyse() -> list[Path]:
    """The report from the control's analysis results (`ANALYSIS`), with each agent's model
    information from its collected `results/holdout-2`, each round's training lengths and the
    separation check run again on the stored part; the paths written.

    Raises:
        ValueError: As `second_holdout_report`.
    """
    analysis = load_analysis(ANALYSIS)
    results = Path(analysis.results)
    per_run = json.loads((results / "per-run-records.json").read_text(encoding="utf-8"))
    problems = json.loads((results / "problems.json").read_text(encoding="utf-8"))
    models = {}
    for row in per_run["rows"]:
        store = Path(analysis.runs) / row["id"]
        if (store / "manifest.json").is_file():
            kept = RecordStore(store)
            if f"results/{RESULT}" in kept.document_names():
                provenance = kept.load_document(f"results/{RESULT}")["provenance"]
                models[row["id"]] = provenance.get("model", {})
    report = second_holdout_report(per_run, problems, load_rules(RULES), models)
    report["training_lengths"] = {name: training_lengths(path) for name, path in RUN_FILES.items()}
    plan = expand(load_specification(SPECIFICATION))
    report["separation"] = [str(finding) for finding in separation(plan, COLLECTIONS, PART)]
    return write_second_holdout(report, results / "report")


def _claim1(at: Mapping[str, Any]) -> dict[str, Any]:
    """The paired comparison (module docstring): 5x5 view at 3e-4 - main at each operation and
    L."""
    tests: list[dict[str, Any]] = []
    for op in OPERATIONS:
        seeds = sorted(at[CONTROL_5X5][op])
        for length in LENGTHS:
            a = [at[CONTROL_5X5][op][seed][length] for seed in seeds]
            main = [at["main"][op][seed][length] for seed in seeds]
            differences = [x - y for x, y in zip(a, main, strict=True)]
            interval = paired(differences)
            spread = statistics.stdev(differences)
            a_mean = statistics.fmean(a)
            tests.append({
                "operation": op, "length": length, "seeds": seeds, "a": a, "main": main,
                "differences": differences, "a_mean": a_mean,
                "main_mean": statistics.fmean(main), "estimate": interval.estimate,
                "low": interval.low, "high": interval.high, "n": interval.n,
                "t": (interval.estimate / (spread / math.sqrt(interval.n))) if spread else None,
                "df": interval.n - 1,
                "reason": "below δ" if a_mean < DELTA - _ROUNDING else None,
            })  # fmt: skip
    return {"tests": tests, "delta": DELTA}


def _claim2(by_seed: Mapping[int, Mapping[int, float]], level: float) -> dict[str, Any]:
    """The level test on one operation (module docstring): the 5x5 view at 3e-4's accuracy at
    each L against `level`, and the scope, the lengths before the first that fails."""
    lengths = {}
    for length in LENGTHS:
        found = runs([values[length] for values in by_seed.values()])
        low, high = found.interval.low, found.interval.high
        lengths[length] = {
            "mean": found.mean, "low": low, "high": high, "n": len(by_seed),
            "holds": passes(None if low is None else low - level, DELTA),
        }  # fmt: skip
    scope = list(itertools.takewhile(lambda length: lengths[length]["holds"], LENGTHS))
    return {"level": level, "delta": DELTA, "lengths": lengths, "scope": scope or "no length"}


def _families(tables: Sequence[Mapping[str, Any]], rules: Rules) -> dict[str, Any]:
    """Each structural family against its uniform-sample complement over a group's runs on one
    operation, by the δ rule (as the rules' `structures` row: a run with nothing left to compare
    is left out, and the pairs any run dropped, with no uniform-sample problem there, are
    listed)."""
    held: dict[str, list[tuple[float, float]]] = {}
    dropped: dict[str, set[tuple[int, ...]]] = {}
    for table in tables:
        for name, found in families(table, uniform=rules.group).items():
            dropped.setdefault(name, set()).update(tuple(pair) for pair in found["dropped"])
            if found["accuracy"] is not None:
                held.setdefault(name, []).append((found["accuracy"], found["reference"]))
    return {
        name: {
            "accuracy": statistics.fmean(a for a, _ in pairs),
            "reference": statistics.fmean(r for _, r in pairs),
            **decide([a - r for a, r in pairs], rules.delta),
            "dropped": sorted(dropped[name]),
        }
        for name, pairs in held.items()
    }


def _markdown(report: Mapping[str, Any]) -> str:
    """The report's tables, every value to three decimals."""
    lines = ["# The second holdout: the report", ""]
    lines += ["## Agents", ""]
    lines.append(", ".join(f"{group} {count}" for group, count in report["counts"].items()))
    lines += ["", f"{LEGEND}."]
    claim1 = report["claim1"]
    lines += ["", f"## The paired comparison: {CONTROL_5X5} against main (paired t)", ""]
    lines += _header(
        "Operation", "L", CONTROL_5X5, "main", f"{CONTROL_5X5} - main [95 % interval]", "t", "df"
    )
    for t in claim1["tests"]:
        lines.append(f"| {t['operation']} | {t['length']} | {_number(t['a_mean'])} | "
                     f"{_number(t['main_mean'])} | {_between(t)} | {_number(t['t'])} | "
                     f"{t['df']} |")  # fmt: skip
    lines += ["", f"## The level test: {CONTROL_5X5}'s accuracy against its level (uncut 95 % "
              "t-interval; holds "
              "when its lower end lies above the level less δ)", ""]  # fmt: skip
    lines += _header(
        "Operation", "Level", "L", f"{CONTROL_5X5} [uncut 95 % interval]", "n", "Holds"
    )
    for op, found in report["claim2"].items():
        for length, at in found["lengths"].items():
            lines.append(f"| {op} | {found['level']:.2f} | {length} | {_interval(at)} | "
                         f"{at['n']} | {_number(at['holds'])} |")  # fmt: skip
    for op, found in report["claim2"].items():
        scope = found["scope"]
        said = (scope if isinstance(scope, str) else f"L = {scope[0]}" if len(scope) == 1
                else f"L = {scope[0]} to {scope[-1]}")  # fmt: skip
        lines.append(f"\nThe level test on {op} holds for {said}.")
    lines += ["", "## Accuracy at each L (mean [95 % t-interval, cut to 0 and 1], n)", ""]
    lines += _header("Group", "Operation", *(f"L = {length}" for length in LENGTHS))
    for group, by_op in report["accuracy"].items():
        for op, by_length in by_op.items():
            cells = [f"{_interval(v)} ({v['n']})" for v in by_length.values()]
            lines.append(f"| {group} | {op} | " + " | ".join(cells) + " |")
    lines += ["", "## Structural families against their uniform-sample complement (the δ rule)",
              "", "Uniform-sample complement: the uniform-sample problems outside the family, at "
              "the family's length pairs, weighted by the family's problems there.",
              "Holds: the lower end of the difference's 95 % t-interval lies above -δ, so the "
              'family is shown within δ of its complement; "no" means not shown within δ, not '
              "shown to be worse.", ""]  # fmt: skip
    lines += _header("Group", "Operation", "Family", "Accuracy", "Uniform-sample complement",
                     "Difference [95 %]", "Runs", "Holds", "Dropped pairs")  # fmt: skip
    for group, by_op in report["families"].items():
        for op, by_family in by_op.items():
            for name, f in by_family.items():
                lines.append(f"| {group} | {op} | {name} | {_number(f['accuracy'])} | "
                             f"{_number(f['reference'])} | {_between(f)} | {f['n']} | "
                             f"{_number(f['holds'])} | "
                             f"{', '.join(str(p) for p in f['dropped']) or '-'} |")  # fmt: skip
    lines += ["", "## GPU-hours of this test alone (from each agent's model rebuild to its "
              "results; training not included)", ""]  # fmt: skip
    lines += _header("Group", "Device", "Agents", "GPU-hours")
    for group, devices in report["gpu"].items():
        for device, held in devices.items():
            lines.append(f"| {group} | {device} | {held['agents']} | {_number(held['hours'])} |")
    if "training_lengths" in report:
        lines += ["", "## Training lengths (largest L of any training problem)", ""]
        for name, by_op in report["training_lengths"].items():
            lines.append(f"- {name}: " + ", ".join(f"{op} {L}" for op, L in by_op.items()))
    if "separation" in report:
        lines += ["", "## Separation", ""]
        lines.append("; ".join(report["separation"]) or "no source shared with any other part")
    return "\n".join(lines) + "\n"


def _interval(found: Mapping[str, Any]) -> str:
    """A mean with its interval."""
    return f"{_number(found['mean'])} [{_number(found['low'])}, {_number(found['high'])}]"
