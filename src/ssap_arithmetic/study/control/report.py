"""The control's report.

The control crosses the field of view (5x5, 9x9) with the learning rate (1e-4, 3e-4) on addition
and subtraction. A configuration doesn't name a cell: the 9x9 view at 1e-4 has the main
configuration's levels and the 5x5 view at 3e-4 the 5x5 view's, the rate being a run setting.
So a cell is a round and a configuration:

- **main**: the baseline's main configuration (3e-4), its longer-length accuracy read on the
  control's test problems;
- **5x5 view at 1e-4**: the redesign's 5x5 view, its longer-length accuracy read on the
  control's test problems;
- **5x5 view at 3e-4**: the control's 5x5 view, on its own test problems;
- **9x9 view at 1e-4**: the control's main configuration, on its own test problems;
- **main trained longer**: the records of `train-longer`, each with its source's row.

Run k of every cell is one seed pair. Every accuracy is as the paper's rules read it, from the
per-problem tables over the uniform-sample problems: the reused cells' `longer-length-control`
tables are read under the name `longer-length`, so main's in-range evidence stays its own draw's
(the baseline's) and its longer-length evidence is the control's.

`round_report(per_run, problems, rules, records, model_costs=..., targets=...)` gives:

- **comparisons**, the paper's comparisons of the control, each named by its pair and L
  (`COMPARISONS`): the 5x5 view against the 9x9 view at 3e-4 (5x5 view at 3e-4 - main) and at
  1e-4 (5x5 view at 1e-4 - 9x9 view at 1e-4) at L = 8, the 9x9 view at 1e-4 against 3e-4
  (9x9 view at 1e-4 - main) at L = 7 and 8, and main trained longer against main at L = 8: each
  side's mean over the seed pairs, and the mean difference, first less second, with its 95 %
  t-interval;
- **estimates**, the rate effect and the interaction at L = 6 to 8, and every cell's accuracy
  there (`at_lengths`);
- **configurations**, the control's two cells' analysis on their own test problems;
- **compared**, the control's two cells and main trained longer against main: the accuracy
  difference main - variation, and the ratios of processed steps and of operations main over
  variation;
- **form**, **trained_longer**, **operations**, **hours**, **runs** and **accounting**.

`write_round_report` writes `report/control.json`, `report/control-runs.csv` and
`report/control.md`: tables only, no figure.
"""

import json
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ssapling.core import load_config
from ssapling.data import RecordStore

from ssap_arithmetic.evaluate.uncertainty import log_ratios, paired
from ssap_arithmetic.evidence.report import accounting, as_csv, described, run_rows
from ssap_arithmetic.evidence.results import load_analysis
from ssap_arithmetic.evidence.rules import (
    MAIN,
    Rules,
    by_length,
    interpretations,
    load_rules,
    measured,
    statement,
    summary,
)
from ssap_arithmetic.study.control.retest import RESULT

__all__ = ["analyse", "round_report", "write_round_report"]

CONFIGS = Path("configs")
RULES = CONFIGS / "baseline" / "rules.yaml"
FIVE = "5x5 view"  # the rules' name of the 5x5 view
REDESIGN_5X5 = "5x5 view at 1e-4"  # the redesign's 5x5 view, at its own rate
CONTROL_5X5 = "5x5 view at 3e-4"  # the control's 5x5 view, at the main configuration's rate
CONTROL_9X9 = "9x9 view at 1e-4"  # the control's main configuration, at the 5x5 view's rate
MAIN_LONGER = "main trained longer"  # the baseline's main runs, trained longer
CELLS = {"main": (2, MAIN), REDESIGN_5X5: (3, FIVE), CONTROL_5X5: (4, FIVE), CONTROL_9X9: (4, MAIN)}
REUSED = ("main", REDESIGN_5X5)  # read on the control's test problems, their later tables
LATER = "longer-length-control"  # their table's name in the problems file
OPERATIONS = ("addition", "subtraction")
LENGTHS = (6, 7, 8)
COMPARISONS = [  # the paper's comparisons of the control: the pair, first, second, L
    ("5x5 against 9x9, at 3e-4", CONTROL_5X5, "main", 8),
    ("5x5 against 9x9, at 1e-4", REDESIGN_5X5, CONTROL_9X9, 8),
    ("9x9: 1e-4 against 3e-4", CONTROL_9X9, "main", 7),
    ("9x9: 1e-4 against 3e-4", CONTROL_9X9, "main", 8),
    ("9x9: trained longer against main", MAIN_LONGER, "main", 8),
]
SELECTED = "trained_steps_selected_path"  # processed steps up to the selected checkpoint
MODEL_COSTS = {  # each round's model costs (python -m ssap_arithmetic.study.model_costs)
    2: Path("records/baseline/model-costs.json"),
    3: Path("records/redesign/model-costs.json"),
    4: Path("records/control/model-costs.json"),
}
CONTINUATIONS = Path("records/control/trained-longer")  # main trained longer's records
TARGETS = CONFIGS / "main-trained-longer.yaml"  # its rows: `runs`


def round_report(
    per_run: Mapping[str, Any],
    problems: Mapping[str, Any],
    rules: Rules,
    records: Sequence[Mapping[str, Any]],
    *,
    model_costs: Mapping[int, Sequence[Mapping[str, Any]]],
    targets: Mapping[str, Mapping[int, Mapping[str, Any]]],
) -> dict[str, Any]:
    """The control's report (module docstring). `records`: main trained longer's, each
    {continuation, costs, table}; `model_costs`: each round's rows; `targets`:
    main-trained-longer.yaml's rows.

    Raises:
        ValueError: The per-run records have no `round` column; or a counted main or 5x5 view at
            1e-4 run or a main trained longer seed (its target above its start) lacks its result
            on the control's test problems, naming each.
    """
    if any("round" not in row for row in per_run["rows"]):
        raise ValueError(
            "the per-run records have no `round` column: the control's cells are a round and a "
            f"configuration ({CONTROL_9X9} has main's levels, {CONTROL_5X5} the 5x5 view's); "
            "build them with the analysis file's `rounds`"
        )
    tables = problems["runs"]
    by_source: dict[str, Mapping[str, Any]] = {}
    for record in records:
        source = record["continuation"]["source"]
        if source in by_source:
            raise ValueError(
                f"two records of {MAIN_LONGER} continue {source}: keep the one tested whole"
            )
        by_source[source] = record
    made: dict[str, Any] = {key: {} for key in (
        "comparisons", "estimates", "at_lengths", "configurations", "compared", "form",
        "trained_longer", "operations", "hours")}  # fmt: skip
    started: list[Mapping[str, Any]] = []
    analysed: dict[tuple[str, str], dict[str, Any]] = {}
    view: dict[str, Any] = {}  # each run's tables as the control reads them
    missing: list[str] = []
    cells: dict[str, dict[str, Any]] = {}
    for operation in OPERATIONS:
        rows: dict[str, list[Any]] = {
            cell: _rows(per_run, rules, round_, name, operation, counted=True)
            for cell, (round_, name) in CELLS.items()
        }
        for round_, name in CELLS.values():
            if round_ == 4:
                started += _rows(per_run, rules, round_, name, operation, counted=False)
        for cell in REUSED:
            for row in rows[cell]:
                own = tables.get(row["id"], {})
                if LATER not in own:
                    missing.append(row["id"])
                    continue
                view[row["id"]] = {**own, "longer-length": own[LATER]}
        for cell in (CONTROL_5X5, CONTROL_9X9):
            for row in rows[cell]:
                view[row["id"]] = tables.get(row["id"], {})
        sources = {row["id"]: row for row in rows["main"]}
        longer_rows, skipped = [], []
        for run, target in sorted(targets.get(operation, {}).items()):
            if target["target"] <= target["start"]:
                skipped.append({"run": run, "source": target["source"]})
                continue
            kept = by_source.get(target["source"])
            source = sources.get(target["source"])
            if kept is None or source is None:
                missing.append(target["source"])
                continue
            identity = f"{MAIN_LONGER}:{source['id']}"
            longer_rows.append({"id": identity, "run": source["run"], "seed": source["seed"],
                            "source": source, "record": kept})  # fmt: skip
            view[identity] = {"longer-length": kept["table"]}
        rows[MAIN_LONGER] = longer_rows
        cells[operation] = {"rows": rows, "skipped": skipped}
    if missing:
        raise ValueError(
            f"no result on the control's test problems for {', '.join(missing)}: run `python -m "
            "ssap_arithmetic.study.control test-reused-agents` (or `train-longer`), then "
            "`ssap-arithmetic records`; no report is made until every pair has every side"
        )
    for operation in OPERATIONS:
        rows = cells[operation]["rows"]
        found = {cell: [measured(row, view, rules) for row in rows[cell]] for cell in rows}
        at = {cell: _at(rows[cell], found[cell]) for cell in rows}
        for pair, first, second, length in COMPARISONS:
            if first == MAIN_LONGER and not rows[MAIN_LONGER]:
                continue  # only if main trained longer ran
            name = _compared_name(pair, length)
            made["comparisons"].setdefault(name, {})[operation] = _tested(
                name, operation, first, second, length, at
            )
        made["at_lengths"][operation] = {
            cell: {length: summary([v[length] for v in at[cell].values() if length in v],
                                   (0.0, 1.0)) for length in LENGTHS}
            for cell in rows
        }  # fmt: skip
        made["estimates"][operation] = _estimates(at)
        stated = {}
        for cell in ("main", CONTROL_5X5, CONTROL_9X9):
            interpreted = interpretations(found[cell], rules)
            stated[cell] = (interpreted, statement(found[cell], interpreted, rules))
        made["configurations"][operation] = {}
        for cell in (CONTROL_5X5, CONTROL_9X9):
            interpreted, said = stated[cell]
            name = CELLS[cell][1]
            analysed[name, f"{operation} {cell}"] = {
                "rows": rows[cell], "found": found[cell], "statement": said}  # fmt: skip
            made["configurations"][operation][cell] = {
                "statement": said,
                "interpretations": interpreted,
                **described(rows[cell], found[cell], rules, operation),
                "at_lengths": by_length(found[cell], rules),
                "at_pairs": _at_pairs(found[cell], rules),
            }
        made["operations"][operation] = _operations(model_costs, operation, rules)
        made["compared"][operation] = _compared(rows, found, stated, made["operations"][operation],
                                                rules)  # fmt: skip
        made["form"][operation] = {
            cell: _form(rows[cell], [r for r in started if _is(r, cell, operation, rules)],
                        stated[cell][1], rules)
            for cell in (CONTROL_5X5, CONTROL_9X9)
        }  # fmt: skip
        made["trained_longer"][operation] = {
            "rows": [_continued(row, rules) for row in rows[MAIN_LONGER]],
            "skipped": cells[operation]["skipped"],
        }
        made["hours"][operation] = {
            **{cell: _hours([(r.get(rules.device or ""), r.get(rules.seconds or ""))
                             for r in rows[cell]]) for cell in (CONTROL_5X5, CONTROL_9X9)},
            MAIN_LONGER: _hours([(r["record"]["continuation"]["device"],
                            r["record"]["continuation"]["wall_clock_seconds"])
                           for r in rows[MAIN_LONGER]]),
        }  # fmt: skip
    made["runs"] = _runs(started, analysed, rules)
    made["accounting"] = accounting({"rows": started}, rules, list(OPERATIONS))
    return made


def write_round_report(made: Mapping[str, Any], results: str | Path) -> dict[str, Path]:
    """Write the report under `results`/report (module docstring); the paths written."""
    folder = Path(results) / "report"
    folder.mkdir(parents=True, exist_ok=True)
    written = {
        "json": folder / "control.json",
        "csv": folder / "control-runs.csv",
        "markdown": folder / "control.md",
    }
    written["json"].write_text(json.dumps(made, indent=1, ensure_ascii=False) + "\n",
                               encoding="utf-8")  # fmt: skip
    written["csv"].write_text(as_csv(made["runs"]), encoding="utf-8")
    written["markdown"].write_text(_markdown(made), encoding="utf-8")
    return written


def analyse(analysis_file: str | Path) -> dict[str, Path]:
    """The control's report from its analysis file (configs/control/analysis.yaml): the per-run
    records and problems file `records` wrote in its results, the paper's rules (`RULES`), main
    trained longer's records (`CONTINUATIONS`), each round's model costs (`MODEL_COSTS`) and the
    targets file; what was written.

    Raises:
        ValueError: As `round_report`.
    """
    analysis = load_analysis(analysis_file)
    results = Path(analysis.results)
    per_run = json.loads((results / "per-run-records.json").read_text(encoding="utf-8"))
    problems = json.loads((results / "problems.json").read_text(encoding="utf-8"))
    records = []
    for folder in sorted(CONTINUATIONS.iterdir()) if CONTINUATIONS.is_dir() else []:
        if not folder.is_dir() or folder.name.endswith(".tmp"):
            continue  # a record cut short is left beside its place as <id>.tmp (retest.py)
        store = RecordStore(folder)
        records.append({
            "continuation": store.load_document("continuation"),
            "costs": store.load_document("costs"),
            "table": store.load_document(f"problems/{RESULT}"),
        })  # fmt: skip
    costs = {round_: json.loads(path.read_text(encoding="utf-8"))
             for round_, path in MODEL_COSTS.items()}  # fmt: skip
    made = round_report(per_run, problems, load_rules(RULES), records, model_costs=costs,
                        targets=load_config(TARGETS)["runs"])  # fmt: skip
    return write_round_report(made, results)


def _is(row: Mapping[str, Any], cell: str, operation: str, rules: Rules) -> bool:
    """Whether a per-run row belongs to `cell` on `operation`: its round and configuration."""
    round_, name = CELLS[cell]
    wanted = {**rules.levels(name), rules.by: operation}
    return row.get("round") == round_ and all(
        row["configuration"].get(f) == v for f, v in wanted.items()
    )


def _rows(
    per_run: Mapping[str, Any], rules: Rules, round_: int, name: str, operation: str, *,
    counted: bool,
) -> list[Mapping[str, Any]]:  # fmt: skip
    """A cell's rows on `operation` (counted ones only, given `counted`), by run."""
    cell = next(c for c, held in CELLS.items() if held == (round_, name))
    found = [row for row in per_run["rows"] if _is(row, cell, operation, rules)
             and (row["counted"] or not counted)]  # fmt: skip
    return sorted(found, key=lambda row: row["run"])


def _at(rows: Sequence[Mapping[str, Any]], found: Sequence[Mapping[str, Any]]) -> dict[int, Any]:
    """Each run's longer-length accuracy at each L, by seed."""
    return {
        row["seed"]: e["collections"]["longer-length"]["at"]
        for row, e in zip(rows, found, strict=True)
        if "longer-length" in e["collections"]
    }


def _compared_name(pair: str, length: int) -> str:
    """A comparison's name: its pair and L."""
    return f"{pair}, L = {length}"


def _tested(
    name: str, operation: str, high: str, low: str, length: int, at: Mapping[str, Any]
) -> dict[str, Any]:
    """One comparison: over the seeds both cells have at `length`, the differences `high` -
    `low`, their mean and 95 % t-interval, and each side's mean over the pairs."""
    seeds = sorted(s for s in at[high] if s in at[low]
                   and length in at[high][s] and length in at[low][s])  # fmt: skip
    unpaired = sorted((set(at[high]) | set(at[low])) - set(seeds))
    differences = [at[high][s][length] - at[low][s][length] for s in seeds]
    interval = paired(differences)
    means = {cell: (statistics.fmean(at[cell][s][length] for s in seeds) if seeds else None)
             for cell in (high, low)}  # fmt: skip
    return {
        "name": name,
        "operation": operation,
        "direction": f"{high} - {low}",
        "length": length,
        "seeds": seeds,
        "unpaired": unpaired,
        "differences": differences,
        "difference": {
            "estimate": interval.estimate,
            "low": interval.low,
            "high": interval.high,
            "n": interval.n,
        },
        "means": means,
    }


def _estimates(at: Mapping[str, Any]) -> dict[str, Any]:
    """The rate effect, 5x5 view at 3e-4 - 5x5 view at 1e-4, and the interaction, (5x5 view at
    3e-4 - main) - (5x5 view at 1e-4 - 9x9 view at 1e-4), at each L, over the seeds that have
    every cell they need."""
    rate: dict[int, Any] = {}
    interaction: dict[int, Any] = {}
    four = (CONTROL_5X5, "main", REDESIGN_5X5, CONTROL_9X9)
    for length in LENGTHS:
        has = {cell: {s for s, v in at[cell].items() if length in v} for cell in four}
        both = sorted(has[CONTROL_5X5] & has[REDESIGN_5X5])
        found = paired([at[CONTROL_5X5][s][length] - at[REDESIGN_5X5][s][length] for s in both])
        rate[length] = {"direction": f"{CONTROL_5X5} - {REDESIGN_5X5}", "estimate": found.estimate,
                        "low": found.low, "high": found.high, "n": found.n}  # fmt: skip
        every = sorted(set.intersection(*has.values()))
        values = [
            (at[CONTROL_5X5][s][length] - at["main"][s][length])
            - (at[REDESIGN_5X5][s][length] - at[CONTROL_9X9][s][length])
            for s in every
        ]
        found = paired(values)
        interaction[length] = {
            "direction": f"({CONTROL_5X5} - main) - ({REDESIGN_5X5} - {CONTROL_9X9})",
            "estimate": found.estimate,
            "low": found.low, "high": found.high, "n": found.n,
            "left_out": sorted(set.union(*has.values()) - set(every)),
        }  # fmt: skip
    return {"rate": rate, "interaction": interaction}


def _at_pairs(found: Sequence[Mapping[str, Any]], rules: Rules) -> dict[str, Any]:
    """A cell's accuracy at each length pair of each collection: the summary over its runs, cut
    to 0 and 1."""
    made: dict[str, Any] = {}
    for collection in (rules.collections.range, rules.collections.beyond):
        held = [e["collections"][collection]["pairs"] for e in found
                if collection in e["collections"]]  # fmt: skip
        pairs = sorted({pair for at in held for pair in at})
        made[collection] = {
            str(pair): summary([at[pair] for at in held if pair in at], (0.0, 1.0))
            for pair in pairs
        }
    return made


def _operations(
    model_costs: Mapping[int, Sequence[Mapping[str, Any]]], operation: str, rules: Rules
) -> dict[str, float | None]:
    """Each cell's operations per step on `operation`, from its own round's model costs; main
    trained longer's the main configuration's, from the baseline's.

    Raises:
        ValueError: A cell's round has no row for its configuration on `operation`, naming
            them: its operations ratio and verdict would read as none, not as missing.
    """
    found: dict[str, float | None] = {}
    for cell, (round_, name) in {**CELLS, MAIN_LONGER: (2, MAIN)}.items():
        wanted = {**rules.levels(name), rules.by: operation}
        found[cell] = next(
            (float(row["operations_per_step"]) for row in model_costs.get(round_, [])
             if dict(row["configuration"]) == wanted),
            None,
        )  # fmt: skip
        if found[cell] is None:
            raise ValueError(
                f"{MODEL_COSTS[round_]} has no row for {cell} ({name}) on {operation}: write it "
                "(python -m ssap_arithmetic.study.model_costs) before the report"
            )
    return found


def _compared(
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    found: Mapping[str, Sequence[Mapping[str, Any]]],
    stated: Mapping[str, Any],
    operations: Mapping[str, float | None],
    rules: Rules,
) -> dict[str, Any]:
    """The control's two cells and main trained longer against main over their seed pairs:
    main - variation in equal-weight longer-length accuracy on the control's test problems; main
    over variation in processed steps and in operations."""
    cost = rules.costs["processed_steps"]
    main = {row["seed"]: (row, e) for row, e in zip(rows["main"], found["main"], strict=True)}
    _, main_said = stated["main"]
    made: dict[str, Any] = {}
    for cell in (CONTROL_5X5, CONTROL_9X9, MAIN_LONGER):
        pairs = []
        for row, e in zip(rows[cell], found[cell], strict=True):
            partner = main.get(row["seed"])
            if partner is None:
                continue
            ours = (row["record"]["costs"]["total"]["trained_steps"] if cell == MAIN_LONGER
                    else row[cost])  # fmt: skip
            pairs.append((partner, e, float(partner[0][cost]), float(ours)))
        difference = paired([
            p[1]["collections"]["longer-length"]["accuracy"]
            - e["collections"]["longer-length"]["accuracy"] for p, e, _, _ in pairs
        ])  # fmt: skip
        steps = log_ratios([(m, v) for _, _, m, v in pairs])
        main_ops, own_ops = operations["main"], operations[cell]
        ratio = None
        if main_ops is not None and own_ops is not None:
            ratio = _interval(log_ratios([(m * main_ops, v * own_ops) for _, _, m, v in pairs]))
        entry: dict[str, Any] = {
            "direction": f"main - {cell}",
            "seeds": [p[0]["seed"] for p, _, _, _ in pairs],
            "difference": _interval(difference),
            "steps": _interval(steps),
            "operations": ratio,
            "main_in_range": main_said["accuracy"][rules.collections.range]["mean"],
        }
        made[cell] = entry
    return made


def _interval(found: Any) -> dict[str, Any]:
    return {"estimate": found.estimate, "low": found.low, "high": found.high, "n": found.n}


def _form(
    rows: Sequence[Mapping[str, Any]],
    started: Sequence[Mapping[str, Any]],
    said: Mapping[str, Any],
    rules: Rules,
) -> dict[str, Any]:
    """A form record of one of the control's two cells on one operation."""
    inner, beyond = rules.collections.range, rules.collections.beyond

    def totalled(field: str) -> dict[str, Any]:
        values = [row[field] for row in rows if row.get(field) is not None]
        return {"total": sum(values), "mean": statistics.fmean(values) if values else None,
                "n": len(values)}  # fmt: skip

    outcomes: dict[str, int] = {}
    for row in rows:
        outcomes[str(row.get("outcome"))] = outcomes.get(str(row.get("outcome")), 0) + 1
    seconds = [row[rules.seconds] for row in rows if rules.seconds and row.get(rules.seconds)]
    shortest = [row[rules.shortest] for row in rows
                if rules.shortest and row.get(rules.shortest) is not None]  # fmt: skip
    return {
        "started": len(started),
        "counted": len(rows),
        "in-range": said["accuracy"][inner],
        "longer-length": said["accuracy"][beyond],
        "shortest": summary(shortest, (0.0, 1.0)),
        "reaching": {c: said["reaching"][c] for c in (inner, beyond)},
        "training_problems": totalled(rules.costs["training_problems"]),
        "processed_steps": totalled(rules.costs["processed_steps"]),
        "processed_steps_selected": totalled(SELECTED),
        "updates": totalled(rules.costs["updates"]),
        "hours": sum(seconds) / 3600 if seconds else None,
        "outcomes": outcomes,
        "invalidations": [
            {"id": row["id"], "run": row["run"], **dict(row["invalidation"])}
            for row in started
            if row.get("invalidation") is not None
        ],
    }


def _continued(row: Mapping[str, Any], rules: Rules) -> dict[str, Any]:
    """One row of main trained longer: its continuation document's counts, its hours beside its
    source's training hours, and its processed steps total (its record's costs)."""
    document = row["record"]["continuation"]
    source = row["source"]
    hours = document["wall_clock_seconds"] / 3600
    seconds = source.get(rules.seconds) if rules.seconds else None
    formation = None if seconds is None else seconds / 3600
    return {
        "run": row["run"],
        "seed": row["seed"],
        **{key: document[key] for key in ("source", "start", "target", "final", "steps_added",
                                          "overshoot", "problems_added", "updates_added",
                                          "device")},
        "hours": hours,
        "formation_hours": formation,
        "total_hours": None if formation is None else hours + formation,
        "processed_steps": row["record"]["costs"]["total"]["trained_steps"],
    }  # fmt: skip


def _hours(held: Sequence[tuple[str | None, float | None]]) -> dict[str, float]:
    """GPU-hours by device."""
    found: dict[str, float] = {}
    for device, seconds in held:
        if device is not None and seconds is not None:
            found[device] = found.get(device, 0.0) + seconds / 3600
    return found


def _runs(
    started: Sequence[Mapping[str, Any]],
    analysed: Mapping[tuple[str, str], Mapping[str, Any]],
    rules: Rules,
) -> list[dict[str, Any]]:
    """The control's two cells' per-run rows (`run_rows`), each with its processed steps up to
    the selected checkpoint and its start."""
    made = run_rows({"rows": started}, analysed, rules)
    by_id = {row["id"]: row for row in started}
    for row in made:
        source = by_id[row["id"]]
        row[SELECTED] = source.get(SELECTED)
        row["started"] = source.get("started")
    return made


def _number(value: Any) -> str:
    """A value to three decimals; a dash for none."""
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    return f"{value:.3f}"


def _between(found: Mapping[str, Any] | None) -> str:
    """An estimate with its interval."""
    if found is None or found.get("estimate") is None:
        return "-"
    return f"{_number(found['estimate'])} [{_number(found['low'])}, {_number(found['high'])}]"


def _markdown(made: Mapping[str, Any]) -> str:
    """The report's tables, every value to three decimals."""
    lines = ["# Control: the report", ""]
    lines += ["## 1. Comparisons: first less second", ""]
    lines += _header("Comparison", "Operation", "L", "First", "Second",
                     "Difference [95 % interval]", "Interval", "n")  # fmt: skip
    for pair, first, second, length in COMPARISONS:
        for operation, entry in made["comparisons"].get(_compared_name(pair, length), {}).items():
            difference = entry["difference"]
            lines.append(
                f"| {pair} | {operation} | {length} | {_number(entry['means'][first])} | "
                f"{_number(entry['means'][second])} | {_between(difference)} | "
                f"{_relative(difference)} | {difference['n']} |"
            )
    lines += ["", "## 2. Estimates (95 % intervals): the rate effect and the interaction", ""]
    lines += _header(
        "Operation",
        "L",
        f"{CONTROL_5X5} - {REDESIGN_5X5}",
        f"({CONTROL_5X5} - main) - ({REDESIGN_5X5} - {CONTROL_9X9})",
    )
    for operation, held in made["estimates"].items():
        for length in LENGTHS:
            lines.append(f"| {operation} | {length} | {_between(held['rate'][length])} | "
                         f"{_between(held['interaction'][length])} |")  # fmt: skip
    lines += ["", "Accuracy at L (mean [95 % interval], n):", ""]
    lines += _header("Operation", "Cell", "L = 6", "L = 7", "L = 8")
    for operation, held in made["at_lengths"].items():
        for cell, at in held.items():
            cells = " | ".join(
                f"{_number(at[length]['mean'])} [{_number(at[length]['low'])}, "
                f"{_number(at[length]['high'])}], {at[length]['n']}"
                for length in LENGTHS
            )
            lines.append(f"| {operation} | {cell} | {cells} |")
    lines += [
        "",
        f"## 3. {CONTROL_5X5}'s and {CONTROL_9X9}'s accuracy and scope on the control's test "
        "problems",
        "",
    ]
    lines += _header("Operation", "Cell", "In-range", "Longer-length",
                     "Reaching (in-range)", "Reported on", "Scope (L)")  # fmt: skip
    for operation, held in made["configurations"].items():
        for cell, c in held.items():
            s = c["statement"]
            r = s["reaching"]["in-range"]
            lines.append(
                f"| {operation} | {cell} | {_mean(s['accuracy']['in-range'])} | "
                f"{_mean(s['accuracy']['longer-length'])} | {r['count']} of {r['n']} | "
                f"{s['reported']} | {s['scope']} |"
            )
    lines += ["", "## 4. Against main: differences main - variation, ratios main over "
              "variation", ""]  # fmt: skip
    lines += _header("Operation", "Cell", "Longer-length difference", "Steps ratio",
                     "FLOPs ratio")  # fmt: skip
    for operation, held in made["compared"].items():
        for cell, c in held.items():
            lines.append(
                f"| {operation} | {cell} | {_between(c['difference'])} | {_between(c['steps'])} "
                f"| {_between(c['operations'])} |"
            )
    lines += ["", "## 5. Form records", ""]
    lines += _header("Operation", "Cell", "Started", "Counted", "Shortest",
                     "Training problems (mean)", "Processed steps total (mean)",
                     "Processed steps selected (mean)",
                     "Updates (mean)", "GPU-hours", "Outcomes", "Invalidations")  # fmt: skip
    for operation, held in made["form"].items():
        for cell, f in held.items():
            outcomes = ", ".join(f"{k} {v}" for k, v in sorted(f["outcomes"].items()))
            lines.append(
                f"| {operation} | {cell} | {f['started']} | {f['counted']} | "
                f"{_mean(f['shortest'])} | {_number(f['training_problems']['mean'])} | "
                f"{_number(f['processed_steps']['mean'])} | "
                f"{_number(f['processed_steps_selected']['mean'])} | "
                f"{_number(f['updates']['mean'])} | {_number(f['hours'])} | {outcomes} | "
                f"{len(f['invalidations'])} |"
            )
    lines += ["", "Main trained longer:", ""]
    lines += _header("Operation", "Run", "Start", "Target", "Final", "Added", "Overshoot",
                     "Problems added", "Updates added", "Processed steps total",
                     "Hours (+ training)",
                     "Device")  # fmt: skip
    for operation, held in made["trained_longer"].items():
        for r in held["rows"]:
            lines.append(
                f"| {operation} | {r['run']} | {r['start']:,} | {r['target']:,} | "
                f"{r['final']:,} | {r['steps_added']:,} | {r['overshoot']:,} | "
                f"{r['problems_added']:,} | {r['updates_added']:,} | {r['processed_steps']:,} | "
                f"{_number(r['hours'])} (+ {_number(r['formation_hours'])}) | {r['device']} |"
            )
        if held["skipped"]:
            lines.append(f"\nSkipped on {operation}: {held['skipped']}")
    lines += ["", "## 6. Operations per step", ""]
    lines += _header("Operation", "main", REDESIGN_5X5, CONTROL_5X5, CONTROL_9X9, MAIN_LONGER)
    for operation, held in made["operations"].items():
        lines.append(f"| {operation} | " + " | ".join(_number(v) for v in held.values()) + " |")
    lines += ["", "## 7. GPU-hours by cell and device", ""]
    lines += _header("Operation", "Cell", "Device", "GPU-hours")
    for operation, held in made["hours"].items():
        for cell, devices in held.items():
            for device, hours in sorted(devices.items()):
                lines.append(f"| {operation} | {cell} | {device} | {_number(hours)} |")
    return "\n".join(lines) + "\n"


def _relative(found: Mapping[str, Any]) -> str:
    """Where an interval lies relative to zero."""
    if found.get("low") is None or found.get("high") is None:
        return "-"
    if found["low"] > 0:
        return "above zero"
    if found["high"] < 0:
        return "below zero"
    return "includes zero"


def _header(*names: str) -> list[str]:
    """A markdown table's header and rule lines."""
    return ["| " + " | ".join(names) + " |", "|" + " --- |" * len(names)]


def _mean(found: Mapping[str, Any]) -> str:
    """A summary as its mean, SD and range."""
    if found.get("mean") is None:
        return "-"
    return (f"{_number(found['mean'])} (SD {_number(found['sd'])}, "
            f"{_number(found['min'])}-{_number(found['max'])})")  # fmt: skip
