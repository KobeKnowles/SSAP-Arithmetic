"""Checks of the δ rule over the baseline, the redesign and the control, from the existing
per-run scores. No training or testing: each round's own per-run records and problems file, read
by the paper's own report code with its writing switched off.

**Sensitivity to δ and to the threshold**, δ in {0.02, 0.05, 0.10} and the threshold in
{0.95, 0.99}, against the reported setting, δ = 0.05 and reaching 0.99 (`reported` in the
output), δ varied everywhere it enters a rule, as one margin:

- the verdicts against the threshold (in-range accuracy reaching it, `unseen`) and the scopes
  (accuracy at each L against in-range accuracy, `larger`) of every configuration. The
  redesign's and the control's decisions on the main configuration that reuse its baseline data
  (its in-range set) are left out: they are the baseline's;
- the holdout widening of a scope that reaches L = 8: the scope carried on over the first
  holdout's lengths;
- the structural-family and teacher-agreement verdicts of the main configuration in range, of
  the redesign and of the control;
- the counts of runs reaching the threshold, in the JSON output only.

How each round's decisions are reached (unchanged code, wrapped to keep what they read):

- the baseline: its report's main loop (`evidence.report.report`), its comparisons from its
  forest plot (`figures/variations.json`);
- the redesign: `ssap_arithmetic.study.redesign.report.analyse`, its writing replaced by
  returning the report;
- the control: `ssap_arithmetic.study.control.report.analyse`, the same.

Every verdict and interval at the reported setting, and the primary panel of every comparison of
the baseline and the redesign, is checked against the published reports (the baseline's
configurations.json, redesign.json, control.json) first. Run from the repository root:

    python -m ssap_arithmetic.study.control.sensitivity

It writes sensitivity.json and sensitivity.md beside the control's reports
(outputs/analysis/control/report).
"""

import dataclasses
import json
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path.cwd()))

import ssap_arithmetic.evidence.rules as rules_module
import ssap_arithmetic.study.control.report as control
import ssap_arithmetic.study.redesign.report as redesign
from ssap_arithmetic.evidence.design import load_design
from ssap_arithmetic.evidence.results import load_analysis

DELTA, REACHING = 0.05, 0.99
GRID = [(delta, reaching) for delta in (0.02, 0.05, 0.10) for reaching in (0.95, 0.99)]
RESULTS = Path("outputs/analysis")
PUBLISHED = {
    2: RESULTS / "baseline/report/configurations.json",
    3: RESULTS / "redesign/report/redesign.json",
    4: RESULTS / "control/report/control.json",
}
OUT = RESULTS / "control/report"
MAIN_CONTROL = "main (control's test problems)"

captured: dict[tuple[int, str, str], list[Mapping[str, Any]]] = {}  # each configuration's found
reported_rows: dict[tuple[int, str, str], list[dict[str, Any]]] = {}
comparisons: list[dict[str, Any]] = []
state: dict[str, Any] = {"round": None, "by_id": {}}


# The wraps: each keeps what the report read, then does what the report does


_decide = rules_module.decide
_interpretations = rules_module.interpretations
_against_main = redesign._against_main


def _named(configuration: Mapping[str, str], rules: Any) -> str:
    return next(
        str(name)
        for name in rules.names()
        if all(configuration.get(f) == v for f, v in rules.levels(name).items())
    )


def interpretations(found: Sequence[Mapping[str, Any]], rules: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = _interpretations(found, rules)
    if not found:
        return rows
    row = state["by_id"][found[0]["id"]]
    name, origin = _named(row["configuration"], rules), row["round"]
    level = row["configuration"][rules.by]
    if state["round"] == 3 and origin == 2:
        return rows  # the baseline's main configuration on its own draw: in the baseline's
    if state["round"] == 4:
        name = {(2, "main"): MAIN_CONTROL, (4, "5x5 view"): control.CONTROL_5X5,
                (4, "main"): control.CONTROL_9X9}[origin, name]  # fmt: skip
    captured[state["round"], name, level] = list(found)
    reported_rows[state["round"], name, level] = rows
    return rows


def _entries(entries: Sequence[Mapping[str, Any]], name: str, level: str) -> dict[str, Any]:
    """The forest's entries of one comparison, by panel (each panel's own measure)."""
    return {
        e["panel"]: e
        for e in entries
        if e["row"] == name and e["marker"] == level and e["panel"] == e["measure"]
    }


def _mean(values: Sequence[Any]) -> float | None:
    given = [float(v) for v in values if v is not None]
    return statistics.fmean(given) if given else None


def against_main(
    entries: Sequence[Mapping[str, Any]],
    rules: Any,
    name: str,
    level: str,
    rows: Sequence[Mapping[str, Any]],
    main: Sequence[Mapping[str, Any]],
    costs: Any,
) -> dict[str, Any]:
    made: dict[str, Any] = _against_main(entries, rules, name, level, rows, main, costs)
    comparisons.append(
        {"round": 3, "variation": name, "level": level, "panels": _entries(entries, name, level),
         "means": (_mean([r.get(redesign.SHARED_ACCURACY) for r in main]),
                   _mean([r.get(redesign.OWN_ACCURACY) for r in rows]))}
    )  # fmt: skip
    return made


for module in (redesign, control):
    module.interpretations = interpretations  # type: ignore[attr-defined]
    module.write_round_report = lambda made, results: made  # type: ignore[attr-defined]
redesign._against_main = against_main


# Each round


def _ids(per_run: Mapping[str, Any]) -> dict[str, Any]:
    return {row["id"]: row for row in per_run["rows"]}


def run_baseline() -> Any:
    analysis = load_analysis("configs/baseline/analysis.yaml")
    assert analysis.rules is not None
    rules = rules_module.load_rules(analysis.rules)
    results = Path(analysis.results)
    per_run = json.loads((results / "per-run-records.json").read_text(encoding="utf-8"))
    tables = json.loads((results / "problems.json").read_text(encoding="utf-8"))["runs"]
    figure = results / "figures" / f"{rules.comparisons}.json"
    entries = json.loads(figure.read_text(encoding="utf-8"))["rows"]
    state.update({"round": 2, "by_id": _ids(per_run)})
    levels = load_design(Path(analysis.design)).factors[rules.by]
    held: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for name in rules.names():  # as evidence.report.report's main loop
        for level in levels:
            rows = rules_module.counted_runs(per_run, rules, name, level)
            if rows:
                interpretations([rules_module.measured(row, tables, rules) for row in rows], rules)
                held[name, level] = rows
    for name in rules.variations:
        for level in levels:
            if (name, level) not in held or ("main", level) not in held:
                continue
            field = rules.accuracy[rules.collections.beyond]  # the forest's primary field
            comparisons.append(
                {"round": 2, "variation": name, "level": level,
                 "panels": _entries(entries, name, level),
                 "means": (_mean([r[field] for r in held["main", level]]),
                           _mean([r[field] for r in held[name, level]]))}
            )  # fmt: skip
    return rules


def run_round(number: int, module: Any, analysis_file: str) -> None:
    results = Path(load_analysis(analysis_file).results)
    per_run = json.loads((results / "per-run-records.json").read_text(encoding="utf-8"))
    state.update({"round": number, "by_id": _ids(per_run)})
    del per_run
    module.analyse(analysis_file)


# Reading a configuration at δ and a threshold


_cache: dict[tuple[Any, ...], Any] = {}


def analysed(key: tuple[int, str, str], delta: float, reaching: float, rules: Any) -> Any:
    """A configuration's interpretations and statement at δ and the threshold `reaching`."""
    if (key, delta, reaching) not in _cache:
        varied = dataclasses.replace(rules, delta=delta, reaching=reaching)
        rows = _interpretations(captured[key], varied)
        _cache[key, delta, reaching] = (rows, rules_module.statement(captured[key], rows, varied))
    return _cache[key, delta, reaching]


# The check of the reported setting


def _same(a: float | None, b: float | None) -> bool:
    return (a is None and b is None) or (a is not None and b is not None and abs(a - b) < 1e-9)


def reported_check(rules: Any) -> list[str]:
    """Every interpretation's verdict and lower end at the reported setting, and every
    comparison's primary panel, against the published reports; the disagreements."""
    problems: list[str] = []
    published: dict[tuple[Any, ...], list[Any]] = {}
    for c in json.loads(PUBLISHED[2].read_text(encoding="utf-8")):
        published[2, c["configuration"], c["level"]] = c["interpretations"]
    for c in json.loads(PUBLISHED[3].read_text(encoding="utf-8"))["configurations"]:
        published[3, c["configuration"], c["level"]] = c["interpretations"]
    report4 = json.loads(PUBLISHED[4].read_text(encoding="utf-8"))
    for operation, cells in report4["configurations"].items():
        for cell, held in cells.items():
            published[4, cell, operation] = held["interpretations"]
    for key, rows in reported_rows.items():
        if key[1] == MAIN_CONTROL:
            continue  # the control publishes no analysis of main
        theirs = published.get(key)
        if theirs is None or len(theirs) != len(rows):
            problems.append(f"{key}: not as published")
            continue
        for mine, other in zip(rows, theirs, strict=True):
            same = all(mine[k] == other[k] for k in ("row", "collection", "split", "holds", "n"))
            if not (same and _same(mine["low"], other["low"])):
                where = f"{mine['row']} {mine['collection']} {mine['split']}"
                problems.append(f"{key} {where}: differs")
    for c in comparisons:
        primary = next(e for e in c["panels"].values() if e["primary"])
        floor = all(m is not None and m < DELTA for m in c["means"])
        expected = "in-range accuracy" if floor else "longer-length accuracy"
        if primary["panel"] != expected:
            problems.append(f"comparison {c['round']} {c['variation']} {c['level']}: floor")
    return problems


# The checks


def _kept(key: tuple[int, str, str], collection: str, rules: Any) -> bool:
    """The control's main configuration: only what it reads on the control's test problems."""
    return key[1] != MAIN_CONTROL or collection != rules.collections.range


Found = list[dict[str, Any]]


def verdicts_and_scopes(rules: Any) -> tuple[Found, Found, Found]:
    """Items 1 and 2, and the counts of runs reaching the threshold: the cells that differ from
    the reported setting."""
    against, scopes, reached = [], [], []
    for key in captured:
        base_rows, base = analysed(key, DELTA, REACHING, rules)
        for delta, reaching in GRID:
            rows, stated = analysed(key, delta, reaching, rules)
            where = {"round": key[0], "configuration": key[1], "operation": key[2],
                     "delta": delta, "reaching": reaching}  # fmt: skip
            unseen = [r["holds"] for r in rows if r["row"] == "unseen"]
            before = [r["holds"] for r in base_rows if r["row"] == "unseen"]
            if unseen != before and _kept(key, rules.collections.range, rules):
                against.append({**where, "reported": before[0], "new": unseen[0]})
            if stated["scope"] != base["scope"]:
                scopes.append({**where, "reported": base["scope"], "new": stated["scope"]})
            for collection, held in stated["reaching"].items():
                was = base["reaching"][collection]
                if held["count"] != was["count"] and _kept(key, collection, rules):
                    reached.append({**where, "collection": collection,
                                     "reported": f"{was['count']} of {was['n']}",
                                     "new": f"{held['count']} of {held['n']}"})  # fmt: skip
    return against, scopes, reached


def widening(rules: Any) -> list[dict[str, Any]]:
    """Item 3: the holdout widening at the cell's δ, for every cell whose scope reaches the
    longer-length set's largest L: each length of the first holdout in turn, accuracy there
    against in-range accuracy, by the δ rule; the scope widens to the last length before the
    first that fails."""
    inner, outer = rules.collections.range, rules.collections.holdout
    made = []
    for key, found in captured.items():
        for delta, reaching in GRID:
            rows, stated = analysed(key, delta, reaching, rules)
            longer = [r["split"] for r in rows if r["row"] == "larger"]
            if not longer or stated["scope"] < max(longer):
                continue
            with_outer = [e["collections"] for e in found
                          if outer in e["collections"] and inner in e["collections"]]  # fmt: skip
            scope, open_, lengths = stated["scope"], True, []
            for length in sorted({length for c in with_outer for length in c[outer]["at"]}):
                held = [c for c in with_outer if length in c[outer]["at"]]
                differences = [c[outer]["at"][length] - c[inner]["accuracy"] for c in held]
                decided = _decide(differences, delta)
                accuracy = rules_module.summary([c[outer]["at"][length] for c in held], (0.0, 1.0))
                lengths.append({"L": length, "accuracy": accuracy["mean"], "low": accuracy["low"],
                                "high": accuracy["high"], "difference_low": decided["low"],
                                "holds": decided["holds"]})  # fmt: skip
                if open_ and decided["holds"] is True:
                    scope = length
                else:
                    open_ = False
            fails = next((x["L"] for x in lengths if x["holds"] is not True), None)
            made.append(
                {"round": key[0], "configuration": key[1], "operation": key[2], "delta": delta,
                 "reaching": reaching, "scope": stated["scope"], "widened": scope,
                 "first_fails": fails, "lengths": lengths}
            )  # fmt: skip
    return made


def table_of(key: tuple[int, str, str], row: str, collection: str, rules: Any) -> str | None:
    """Item 4: the results a family or agreement verdict belongs to, if item 4 checks it: the
    baseline's main configuration in range, the redesign's or the control's."""
    round_, name, _ = key
    if round_ == 2 and name == "main" and collection == rules.collections.range:
        return "baseline families" if row == "structures" else "baseline agreement"
    if round_ == 3:
        return "redesign families" if row == "structures" else "redesign agreement"
    if round_ == 4 and _kept(key, collection, rules):
        return "control families" if row == "structures" else "control agreement"
    return None


def families(rules: Any) -> list[dict[str, Any]]:
    """Item 4: each change of a family or agreement verdict in those results."""
    made = []
    for key in captured:
        base_rows, _ = analysed(key, DELTA, REACHING, rules)
        for delta, reaching in GRID:
            rows, _ = analysed(key, delta, reaching, rules)
            for before, now in zip(base_rows, rows, strict=True):
                if before["row"] not in ("structures", "procedure"):
                    continue
                table = table_of(key, before["row"], before["collection"], rules)
                if table is None or before["holds"] == now["holds"]:
                    continue
                made.append(
                    {"table": table, "round": key[0], "configuration": key[1],
                     "operation": key[2], "collection": before["collection"],
                     "measure": before["split"] or "teacher agreement", "delta": delta,
                     "reaching": reaching, "reported": before["holds"], "new": now["holds"]}
                )  # fmt: skip
    return made


# The output


def _f(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "holds" if value else "fails"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    if not rows:
        return ["None.", ""]
    return [
        "| " + " | ".join(header) + " |",
        "|" + " --- |" * len(header),
        *["| " + " | ".join(_f(x) for x in row) + " |" for row in rows],
        "",
    ]


def markdown(made: Mapping[str, Any]) -> str:
    cell = ["Round", "Configuration", "Operation", "(δ, threshold)"]

    def at(x: Mapping[str, Any]) -> list[Any]:
        return [x["round"], x["configuration"], x["operation"], f"({x['delta']}, {x['reaching']})"]

    lines = [
        "# The δ rule: sensitivity to δ and to the threshold of 0.99",
        "",
        "Script: src/ssap_arithmetic/study/control/sensitivity.py (its docstring says what each "
        "check does).",
        f"Check of the reported setting against the published reports: "
        f"{len(made['reported_problems'])} "
        "disagreements.",
        "",
        "## 1. Verdicts on reaching the threshold that differ from δ = 0.05, reaching 0.99",
        "",
        *_table(
            [*cell, "Reported", "New"], [[*at(x), x["reported"], x["new"]] for x in made["against"]]
        ),
        "## 2. Scopes (largest L) that differ",
        "",
        *_table(
            [*cell, "Reported", "New"], [[*at(x), x["reported"], x["new"]] for x in made["scopes"]]
        ),
        "## 3. Holdout widening for scopes reaching L = 8",
        "",
        *_table(
            [
                *cell,
                "Scope",
                "Widened to",
                "L",
                "Accuracy [95% CI]",
                "Diff. low",
                "Holds",
                "First fails",
            ],
            [
                [
                    *at(x),
                    x["scope"],
                    x["widened"],
                    y["L"],
                    f"{y['accuracy']:.3f} [{y['low']:.3f}, {y['high']:.3f}]",
                    y["difference_low"],
                    y["holds"],
                    x["first_fails"],
                ]
                for x in made["widening"]
                for y in x["lengths"]
            ],
        ),
        "## 4. Family and teacher-agreement verdicts that differ",
        "",
        *_table(
            ["Table", *cell, "Collection", "Family or measure", "Reported", "New"],
            [
                [x["table"], *at(x), x["collection"], x["measure"], x["reported"], x["new"]]
                for x in made["families"]
            ],
        ),
    ]
    if made["reported_problems"]:
        lines += ["## Disagreements with the published reports", "",
                  *[f"- {p}" for p in made["reported_problems"]]]  # fmt: skip
    return "\n".join(lines) + "\n"


def main() -> None:
    rules = run_baseline()
    run_round(3, redesign, "configs/redesign/analysis.yaml")
    run_round(4, control, "configs/control/analysis.yaml")
    problems = reported_check(rules)
    against, scopes, reached = verdicts_and_scopes(rules)
    made = {"reported_problems": problems, "against": against, "scopes": scopes,
            "widening": widening(rules), "families": families(rules),
            "reaching": reached}  # fmt: skip
    text = markdown(made)
    (OUT / "sensitivity.json").write_text(
        json.dumps(made, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (OUT / "sensitivity.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
