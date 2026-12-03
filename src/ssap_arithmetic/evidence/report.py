"""The paper's tables: the documents the paper's numbers come from.

`report(per_run, problems, stored, entries, rules, factors)` computes everything from the files
the `records` command wrote (and the entries of the forest the rules name for their
comparisons), and `write_report` writes it into `<results>/report/`:

- `accounting.json`, the run accounting: per configuration and operation, how many runs were
  started, are done, counted, failed or running, and each invalidation with its fault and
  reason;
- `results-main.json`: the main configuration by operation (accuracy, the runs reaching 0.99,
  costs, hours, efficiency, agreement);
- `families-in-range.json`: each structural family against its uniform-sample reference, per
  collection, with the δ rule's outcome;
- `configurations.json`: every configuration and operation, with its statement, its
  interpretations, the shortest problems' accuracy and the grouped accuracies (division by
  divisor length, each the equal-weight mean of its length pairs, from the tables);
- `comparisons.json`: each variation against the main configuration; with `share` in the
  rules, that variation's comparison also gives the main configuration's steps that aren't
  workspace actions as a share of its steps;
- `reporting-choices-detail.json` and `reporting-choices.json`, the checks on reporting choices:
  every conclusion, and the tally;
- `diagnostic.json`: a variation's accuracy at the main configuration's step limit;
- `runs.csv`: one row per run;
- `first-holdout.json`, the first holdout's results: per configuration and operation, the
  holdout collection's accuracy and the runs reaching 0.99 there, and each family against its
  uniform-sample reference there, once the holdout results are in.

**A mean over correct problems** (efficiency, teacher agreement) takes the runs with at least
`at_least` correct problems on the collection, and says how many qualify.

**The step limit diagnostic.** A variation taught without utterances has a shorter teacher
trajectory, so a smaller step limit. Its accuracy at the main configuration's step limit is
read from the submission steps: a problem counts when it was solved, under the longer step
limit if need be, in at most the main configuration's step limit. That reading is sound only
where the longer record reaches that far, so the largest ratio of the two teachers' steps is
reported first, with whether every problem is covered.

**The first holdout.** Each family's accuracy on the holdout collection is decided against its
uniform-sample reference there, by the δ rule.
"""

import csv
import io
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ssap_arithmetic.evaluate.uncertainty import paired

from .measures import equal_weight, merged, within
from .reporting_choices import choice_conclusions, tally
from .rules import (
    MAIN,
    Rules,
    by_length,
    comparison,
    counted_runs,
    decide,
    interpretations,
    measured,
    reaching,
    statement,
    summary,
)

__all__ = [
    "accounting",
    "as_csv",
    "described",
    "holdout_results",
    "report",
    "run_rows",
    "share",
    "step_limit_diagnostic",
    "write_report",
]

_DONE = ("completed", "phase_budget")
# A stage outcome in the paper's words, where they differ from the records': the records keep
# the code's words, so every record stays alike.
_PAPER_OUTCOME = {"budget": "cap", "without_progress": "without progress"}


def accounting(
    per_run: Mapping[str, Any], rules: Rules, levels: Sequence[str]
) -> list[dict[str, Any]]:
    """The run accounting: per configuration and level with an entry, how many runs were
    started (the per-run records' rows), are done, counted, failed or running, each
    invalidation, and each restarted attempt (none for a row without `restarts`)."""
    rows = []
    for name in rules.names():
        for level in levels:
            wanted = {**rules.levels(name), rules.by: level}
            own = [r for r in per_run["rows"]
                   if all(r["configuration"].get(f) == v for f, v in wanted.items())]  # fmt: skip
            if not own:
                continue
            rows.append(
                {
                    "configuration": name,
                    "level": level,
                    "started": len(own),
                    "done": sum(r["status"] in _DONE for r in own),
                    "counted": sum(bool(r["counted"]) for r in own),
                    "failed": sum(r["status"] == "failed" for r in own),
                    "running": sum(r["status"] == "running" for r in own),
                    "invalidated": [
                        {"id": r["id"], "run": r["run"], "fault": r["invalidation"]["fault"],
                         "reason": r["invalidation"]["reason"]}
                        for r in own if r["invalidation"] is not None
                    ],
                    "restarts": [
                        {"id": each["id"], "run": r["run"], "reason": each["reason"]}
                        for r in own for each in r.get("restarts") or ()
                    ],
                }
            )  # fmt: skip
    return rows


def _over_correct(
    found: Sequence[Mapping[str, Any]], collection: str, measure: str, rules: Rules
) -> dict[str, Any]:
    """A configuration's mean of a measure over correct problems (module docstring)."""
    values = [
        e["collections"][collection][measure]
        for e in found
        if collection in e["collections"]
        and e["collections"][collection]["correct"] >= rules.at_least
        and e["collections"][collection][measure] is not None
    ]
    bounds = (0.0, 1.0) if measure == "agreement" else None
    return {**summary(values, bounds), "qualify": len(values), "of": len(found)}


def _field(rows: Sequence[Mapping[str, Any]], name: str | None) -> list[float]:
    return [] if name is None else [r[name] for r in rows if r.get(name) is not None]


def _search(rules: Rules, name: str) -> dict[str, Any] | None:
    """The configuration's search cost, from its selection record, if there is one."""
    if rules.search is None:
        return None
    record = Path(rules.search) / f"{name}.json"
    if not record.is_file():
        return None
    held = json.loads(record.read_text(encoding="utf-8"))
    return {"runs": held["executions"], "gpu_hours": held["gpu_hours"]}  # the record's key


def _grouped(
    found: Sequence[Mapping[str, Any]], rules: Rules, level: str
) -> dict[str, dict[int, dict[str, Any]]]:
    """Each grouping declared for `level`, as a summary over the runs at each value v of its
    entry: a run's value there is the equal-weight mean of its uniform-sample accuracies by
    length pair over the pairs whose entry is v (the paper's accuracy). A grouping whose
    collection no run has a table for yet (a holdout, before its test) is left out."""
    made = {}
    for name, grouped in rules.grouped.items():
        if level not in grouped.levels:
            continue
        if not any(grouped.collection in e["collections"] for e in found):
            continue
        held: dict[int, list[float]] = {}
        for e in found:
            pairs = e["collections"].get(grouped.collection, {}).get("pairs", {})
            own: dict[int, list[float]] = {}
            for pair, value in pairs.items():
                own.setdefault(pair[grouped.entry], []).append(value)
            for key, values in own.items():
                held.setdefault(key, []).append(statistics.fmean(values))
        made[name] = {key: summary(values, (0.0, 1.0)) for key, values in sorted(held.items())}
    return made


def described(
    rows: Sequence[Mapping[str, Any]],
    found: Sequence[Mapping[str, Any]],
    rules: Rules,
    level: str,
) -> dict[str, Any]:
    """What the results tables say of a configuration beside its statement: its costs, hours
    and devices, efficiency and agreement per collection, the shortest problems' accuracy and
    the grouped accuracies."""
    seconds = _field(rows, rules.seconds)
    devices: dict[str, int] = {}
    for row in rows:
        device = row.get(rules.device) if rules.device is not None else None
        if device is not None:
            devices[device] = devices.get(device, 0) + 1
    collections = (rules.collections.range, rules.collections.beyond)
    grouped = _grouped(found, rules, level)
    return {
        "costs": {name: summary(_field(rows, field)) for name, field in rules.costs.items()},
        "hours": {"total": sum(seconds) / 3600 if seconds else None, "devices": devices},
        "efficiency": {c: _over_correct(found, c, "efficiency", rules) for c in collections},
        "agreement": {c: _over_correct(found, c, "agreement", rules) for c in collections},
        "shortest": summary(_field(rows, rules.shortest), (0.0, 1.0)),
        "grouped": grouped,
    }


def step_limit_diagnostic(
    analysed: Mapping[tuple[str, str], Mapping[str, Any]],
    tables: Mapping[str, Any],
    rules: Rules,
) -> list[dict[str, Any]]:
    """The variation's accuracy at the main configuration's step limit, per level (module
    docstring)."""
    chosen = rules.diagnostic
    if chosen is None:
        return []
    made = []
    for (name, level), held in analysed.items():
        if name != chosen.variation or (MAIN, level) not in analysed:
            continue
        mains = [tables.get(r["id"], {}) for r in analysed[MAIN, level]["rows"]]
        entry: dict[str, Any] = {"variation": name, "level": level, "collections": {}}
        for collection in (rules.collections.range, rules.collections.beyond):
            reference = next((own[collection] for own in mains if collection in own), None)
            if reference is None:
                continue
            teach = dict(zip(reference["ids"], reference["measurements"]["t_teach"], strict=True))
            limits = {identity: math.ceil(chosen.step_limit * t) for identity, t in teach.items()}
            values, largest = [], 0.0
            for row in held["rows"]:
                own = tables.get(row["id"], {})
                if collection not in own:
                    continue
                longer = own.get(f"{rules.reporting_choices.double_limit}-{collection}")
                table = merged(own[collection], longer)
                ratios = [
                    teach[i] / t
                    for i, t in zip(table["ids"], table["measurements"]["t_teach"], strict=True)
                ]
                largest = max([largest, *ratios])
                value = equal_weight(within(table, limits), group=rules.group)
                if value is not None:
                    values.append(value)
            entry["collections"][collection] = {
                "largest_ratio": largest,
                "covered": chosen.step_limit * largest <= chosen.covered,
                "accuracy": summary(values, (0.0, 1.0)),
                "own_step_limit": held["statement"]["accuracy"][collection],
            }
        made.append(entry)
    return made


def holdout_results(
    analysed: Mapping[tuple[str, str], Mapping[str, Any]], rules: Rules
) -> list[dict[str, Any]]:
    """The first holdout's results (module docstring): per configuration and level with
    holdout results, the holdout collection's accuracy and the runs reaching 0.99 there, and
    each family's outcome on it."""
    outer, inner = rules.collections.holdout, rules.collections.range
    if outer is None:
        return []
    made = []
    for key, held in analysed.items():
        with_outer = [e["collections"] for e in held["found"]
                      if outer in e["collections"] and inner in e["collections"]]  # fmt: skip
        if not with_outer:
            continue
        names = list(dict.fromkeys(f for c in with_outer for f in c[outer]["families"]))
        families = []
        for family in names:
            own = [c[outer]["families"][family] for c in with_outer
                   if family in c[outer]["families"]]  # fmt: skip
            # a run with nothing left to compare is left out
            pairs = [f["accuracy"] - f["reference"] for f in own if f["accuracy"] is not None]
            dropped = sorted({tuple(pair) for f in own for pair in f["dropped"]})
            families.append({"split": family, **decide(pairs, rules.delta), "dropped": dropped})
        values = [c[outer]["accuracy"] for c in with_outer if c[outer]["accuracy"] is not None]
        made.append(
            {
                "configuration": key[0],
                "level": key[1],
                "accuracy": summary(values, (0.0, 1.0)),
                "reaching": reaching(values, rules.reaching),
                "families": families,
            }
        )
    return made


def share(
    entries: Sequence[Mapping[str, Any]],
    mains: Sequence[Mapping[str, Any]],
    rules: Rules,
    level: str,
) -> dict[str, Any]:
    """The main configuration's steps that aren't workspace actions, as a share of its steps, in
    the comparison of `rules.share`'s variation on `level` (module docstring). Per seed pair,
    1 - workspace / steps of the pair's main run: in training (`training`), over the pairs of
    the comparison's cost panel, from the main rows `mains`, a pair whose main run has no value
    for either field left out and named; in testing (`testing`), over the pairs both of the
    forest's measures keep, from their main sides, on the table they read."""
    chosen = rules.share
    assert chosen is not None
    own = [e for e in entries if e["row"] == chosen.variation and e["marker"] == level]
    (cost,) = [e for e in own if e["panel"] == e["measure"] == rules.cost]
    (steps,) = [e for e in own if e["measure"] == chosen.testing.steps]
    (workspace,) = [e for e in own if e["measure"] == chosen.testing.workspace]
    main_of = {row["run"]: row for row in mains}
    training, left_out = [], []
    for pair in cost["pairs"]:
        row = main_of[pair["run"]]
        named = (chosen.training.steps, chosen.training.workspace)
        missing = [field for field in named if row[field] is None]
        if missing:
            left_out.append({"run": pair["run"], "missing": ", ".join(missing)})
            continue
        part = row[chosen.training.workspace] / row[chosen.training.steps]
        training.append({"run": pair["run"], "value": 1 - part})
    workspace_of = {pair["run"]: pair["first"] for pair in workspace["pairs"]}
    testing = [
        {"run": pair["run"], "value": 1 - workspace_of[pair["run"]] / pair["first"]}
        for pair in steps["pairs"]
        if pair["run"] in workspace_of
    ]
    return {
        "training": {
            **summary([pair["value"] for pair in training], (0.0, 1.0)),
            "pairs": training,
            "left_out": left_out,
        },
        "testing": {
            **summary([pair["value"] for pair in testing], (0.0, 1.0)),
            "read_on": steps["read_on"],
            "pairs": testing,
        },
    }


def report(
    per_run: Mapping[str, Any],
    problems: Mapping[str, Any],
    stored: Mapping[str, Any],
    entries: Sequence[Mapping[str, Any]],
    rules: Rules,
    factors: Mapping[str, Sequence[str]],
    designed: Sequence[Mapping[str, str]] | None = None,
    *,
    model_costs: Sequence[Mapping[str, Any]] | None = None,
    second_stage: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Every table, by its file's name without the suffix (module docstring). `entries` are the
    forest's (the figure `rules.comparisons`).

    Given `designed`, the design's configurations, a configuration on a level that runs of the
    per-run records are counted for but the design doesn't have is refused: another round's
    runs, in this round's ledger, never reach its tables.

    Raises:
        ValueError: As above, naming the configuration and level.
    """
    tables = problems["runs"]
    levels = list(factors[rules.by])
    analysed: dict[tuple[str, str], dict[str, Any]] = {}
    for name in rules.names():
        for level in levels:
            rows = counted_runs(per_run, rules, name, level)
            if not rows:
                continue
            if designed is not None and {**rules.levels(name), rules.by: level} not in designed:
                raise ValueError(
                    f"the per-run records count runs of {name} on {level}, which the design "
                    "doesn't have: another round's entries in this round's ledger?"
                )
            found = [measured(row, tables, rules) for row in rows]
            decided = interpretations(found, rules)
            stated = statement(found, decided, rules)
            analysed[name, level] = {
                "rows": rows,
                "found": found,
                "interpretations": decided,
                "statement": stated,
            }
    compared = {}
    for name in rules.variations:
        for level in levels:
            if (name, level) in analysed and (MAIN, level) in analysed:
                operations = _operations(model_costs, rules, name, level)
                compared[name, level] = comparison(entries, rules, name, level, operations)
                if rules.share is not None and rules.share.variation == name:
                    mains = analysed[MAIN, level]["rows"]
                    compared[name, level]["share"] = share(entries, mains, rules, level)
    missing = stored.get("missing", {})  # a run missing an evaluation's set has none complete
    complete = {run: sets for run, sets in stored["runs"].items() if run not in missing}
    conclusions = choice_conclusions(analysed, tables, complete, rules)
    configurations = [
        {
            "configuration": name,
            "level": level,
            "statement": held["statement"],
            "interpretations": held["interpretations"],
            **described(held["rows"], held["found"], rules, level),
            "at_lengths": by_length(held["found"], rules),
        }
        for (name, level), held in analysed.items()
    ]
    results_main = [
        {**row, "search": _search(rules, MAIN)}
        for row in configurations
        if row["configuration"] == MAIN
    ]
    families_in_range = [
        {"level": row["level"], **outcome}
        for row in configurations
        if row["configuration"] == MAIN
        for outcome in row["interpretations"]
        if outcome["row"] == "structures"
    ]
    comparisons = list(compared.values())
    each: dict[str, Any] = {}
    if second_stage is not None:
        checks = [
            {
                "variation": name,
                "level": level,
                "full": compared[name, level]["difference"]["estimate"],
                **_stage_check(per_run, entries, rules, name, level, first),
            }
            for (name, level) in compared
            for first in [second_stage.get(name)]
            if first is not None
        ]
        each["second_stage"] = {"comparisons": checks, **agreement(checks)}
    return {
        **each,
        "tables": tables,
        "accounting": accounting(per_run, rules, levels),
        "results-main": results_main,
        "families-in-range": families_in_range,
        "configurations": configurations,
        "comparisons": comparisons,
        "reporting-choices-detail": conclusions,
        "reporting-choices": tally(conclusions),
        "diagnostic": step_limit_diagnostic(analysed, tables, rules),
        "runs": run_rows(per_run, analysed, rules),
        "analysed": analysed,
    }


def run_rows(
    per_run: Mapping[str, Any],
    analysed: Mapping[tuple[str, str], Mapping[str, Any]],
    rules: Rules,
) -> list[dict[str, Any]]:
    """One row per run started, counted or not (a restarted attempt is its run's), with its
    round where the per-run records have one and its restarts' reasons, joined by " | "."""
    by_id = {e["id"]: e for held in analysed.values() for e in held["found"]}
    fields = [*rules.accuracy.values(), *rules.costs.values()]
    fields += [f for f in (rules.shortest, rules.seconds, rules.device) if f is not None]
    rows = []
    for row in per_run["rows"]:
        made = {"id": row["id"], **({"round": row["round"]} if "round" in row else {}),
                **row["configuration"], "run": row["run"],
                "seed": row.get("seed"), "status": row["status"], "counted": row["counted"],
                "invalidation": (row["invalidation"] or {}).get("fault"),
                "restarts": " | ".join(each["reason"] for each in row.get("restarts") or ())
                or None,
                "stage": row.get("stage"),
                "outcome": _PAPER_OUTCOME.get(row.get("outcome"), row.get("outcome"))}  # fmt: skip
        made |= {field: row.get(field) for field in fields}
        measures = by_id.get(row["id"], {"collections": {}})["collections"]
        for collection in (rules.collections.range, rules.collections.beyond):
            held = measures.get(collection, {})
            for measure in ("agreement", "efficiency", "correct"):
                made[f"{collection}_{measure}"] = held.get(measure)
        rows.append(made)
    return rows


def as_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    """Rows as CSV, their columns in the order first met."""
    columns = list(dict.fromkeys(name for row in rows for name in row))
    out = io.StringIO()
    writer = csv.DictWriter(out, columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def _plain(value: Any) -> Any:
    """`value` as JSON holds it: a mapping's tuple keys as text."""
    if isinstance(value, Mapping):
        return {str(key): _plain(held) for key, held in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(held) for held in value]
    return value


def write_report(results: Path, made: Mapping[str, Any], rules: Rules) -> list[Path]:
    """Write the report `made` (`report`'s) under `results` (module docstring); with holdout
    results, `first-holdout.json` too. The files written."""
    folder = Path(results) / "report"
    written = []

    def write(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        beside = path.with_name(f"{path.name}.tmp")
        beside.write_bytes(text.encode("utf-8"))
        beside.replace(path)
        written.append(path)

    def dump(contents: Any) -> str:
        return json.dumps(_plain(contents), indent=1, ensure_ascii=False) + "\n"

    for name in ("accounting", "results-main", "families-in-range", "configurations",
                 "comparisons", "reporting-choices-detail", "reporting-choices",
                 "diagnostic"):  # fmt: skip
        write(folder / f"{name}.json", dump(made[name]))
    write(folder / "runs.csv", as_csv(made["runs"]))
    if "second_stage" in made:
        write(folder / "second-stage.json", dump(made["second_stage"]))
    holdout = holdout_results(made["analysed"], rules)
    if holdout:
        write(folder / "first-holdout.json", dump(holdout))
    return written


def _operations(
    costs: Sequence[Mapping[str, Any]] | None, rules: Rules, name: str, level: str
) -> tuple[float, float] | None:
    """Main's and the variation `name`'s operations per step on `level`, from the model costs'
    rows: each configuration in full, the main one with the variation's one level changed; None
    without a row for either."""
    if costs is None:
        return None
    main = {**rules.main, rules.by: level}
    changed = rules.variations[name]
    variation = {**main, changed.factor: changed.level}

    def per_step(configuration: Mapping[str, str]) -> float | None:
        return next(
            (float(row["operations_per_step"]) for row in costs
             if dict(row["configuration"]) == configuration),
            None,
        )  # fmt: skip

    found = per_step(main), per_step(variation)
    return None if found[0] is None or found[1] is None else (found[0], found[1])


def second_stage(
    per_run: Mapping[str, Any],
    entries: Sequence[Mapping[str, Any]],
    rules: Rules,
    name: str,
    level: str,
    first: int,
) -> dict[str, Any]:
    """The baseline's second-stage check of one comparison: the variation's counted runs from
    run `first`, each paired with the main configuration's counted run of its seed (the per-run
    records' `seed`, from the ledger); each side's value is the full comparison's primary
    entry's at that run's number, so the check reads the same collection; the mean difference,
    main less variation, and its t-interval; and the runs no main run shares a seed with."""
    variations = [row for row in counted_runs(per_run, rules, name, level) if row["run"] >= first]
    mains = {row["seed"]: row for row in counted_runs(per_run, rules, MAIN, level)}
    primary = next(
        e for e in entries if (e["row"], e["marker"], e["primary"]) == (name, level, True)
    )
    by_run = {pair["run"]: pair for pair in primary["pairs"]}
    differences, unpaired = [], []
    for row in variations:
        main = mains.get(row["seed"])
        if main is None or main["run"] not in by_run or row["run"] not in by_run:
            unpaired.append({"id": row["id"], "run": row["run"], "seed": row["seed"]})
            continue
        differences.append(by_run[main["run"]]["first"] - by_run[row["run"]]["second"])
    interval = paired(differences) if differences else None
    return {
        "n": len(differences),
        "estimate": None if interval is None else interval.estimate,
        "low": None if interval is None else interval.low,
        "high": None if interval is None else interval.high,
        "unpaired": unpaired,
    }


_stage_check = second_stage  # `report`'s keyword of the same name would hide it there


def agreement(checks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Whether each second-stage check's direction agrees with its full comparison's: the sign
    of the mean difference; a zero or missing mean on either side is neither. The count that
    agree, and those that disagree or are neither."""
    agree, disagree, neither = 0, [], []
    for check in checks:
        named = {"variation": check["variation"], "level": check["level"]}
        full, own = check["full"], check["estimate"]
        if not full or not own:
            neither.append(named)
        elif (full > 0) == (own > 0):
            agree += 1
        else:
            disagree.append(named)
    return {"agree": agree, "disagree": disagree, "neither": neither}
