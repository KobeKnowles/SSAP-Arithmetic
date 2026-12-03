"""The redesign's report.

The redesign trains the baseline's seven variations on addition and subtraction, paired by seed
with the main configuration's 10 baseline runs. The paper's redesign: "Both configurations of a
pair are therefore tested on the same longer-length problems", and every comparison here is made
on those problems: comparisons of teacher agreement, efficiency and steps also use the
longer-length test set, and where fewer than two seed pairs both solve at least 20 of the same
uniform-sample problems there, the report gives each configuration's value without a comparison.

`round_report(per_run, problems, rules, configurations, predictions, ...)` is a pure function of
the files the `records` command wrote over the baseline's and the redesign's ledgers, the analysis
rules file, the redesign's design and the record of the paper's predictions (`PREDICTIONS`):

- **each of the redesign's configurations on its operation:** `evidence.rules`'s `measured`,
  `interpretations` and `statement` over its own counted runs, on its own test problems (its
  `in-range` and `longer-length` tables are the redesign's), its accuracy at each L
  (`by_length`), and `described` (costs, hours, efficiency, agreement); with the main
  configuration's in-range accuracy beside it, from its own runs on the baseline's test problems;
- **the comparison:** each counted run of the redesign with the main configuration's counted run
  on the same operation that shares its seed (the paper's seed pair); at each L both have, the
  main agent's accuracy on the shared test problems (`SHARED`, its later field) less the
  redesign agent's (`OWN`), each the equal-weight mean of its length pairs at L (`value_at`);
  per L the mean with its t-interval over the pairs and the resolved direction ("main", the
  variation's name, or None). The paper's predictions about the field of view (the record's
  `predictions`) are the by-length tests at the lengths they name; the other lengths are
  descriptive. A redesign run no main run shares a seed with is `unpaired`; a main partner
  without the shared result is `missing`;
- **the runs:** `evidence.report`'s per-run rows (`run_rows`: one per run started) for the
  redesign's configurations, and the redesign's hours, over its counted runs (as the baseline's
  are);
- **the first holdout's results**, by `evidence.report`'s `holdout_results`;
- **the runs tested before the predictions:** how many of the redesign's counted runs had ended
  (each one's final test on its test problems runs just before it ends) before the predictions
  were recorded (the record's `recorded`), in all and by configuration;
- **the main configuration on the redesign's test problems**, per operation of the redesign's
  design, over its counted runs there: its equal-weight accuracy (`SHARED_ACCURACY`) as
  `evidence.rules`'s `summary`; its accuracy at each L (`SHARED`); and, given the forest's
  settings, its problems measures by the value rule below, its table of
  `rules.collections.beyond` being the one on the redesign's test problems (the forest's
  `finals` for the main configuration);
- **the problems measures of each of the 14 comparisons** (seven variations on two operations):
  every entry of the forest's row whose measure reads problems, with its kind (the measure's
  `problems`), the pairs used and those left out. With two or more pairs used, and not at floor,
  the forest's estimate and interval. With fewer, or at floor, no estimate or interval but
  `values`: each configuration's value, the main configuration's on the redesign's test
  problems, the variation's on its own. A configuration's value (the paper's measures) is the
  mean over its counted runs with at least `rules.at_least` correct uniform-sample problems on
  the set, each run's value the mean over its own correct uniform-sample problems
  (`over_correct`), with how many qualify; workspace steps are steps less no-op steps;
- **the run accounting:** `evidence.report`'s `accounting`, over the redesign's own runs;
- **the utterance share:** in the comparison of `rules.share`'s variation, `evidence.report`'s
  `share`.

`write_round_report(made, results)` writes `report/redesign.json` and
`report/redesign-runs.csv`. It refuses, writing nothing, while a main partner is missing its
shared result.
"""

import json
import statistics
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from ssap_arithmetic.evaluate.uncertainty import paired
from ssap_arithmetic.evidence.design import load_design
from ssap_arithmetic.evidence.figures import ForestFigure, _retabled, load_figures, value_at
from ssap_arithmetic.evidence.measures import over_correct
from ssap_arithmetic.evidence.report import (
    _operations,
    accounting,
    as_csv,
    described,
    holdout_results,
    run_rows,
    share,
)
from ssap_arithmetic.evidence.results import load_analysis, load_model_costs
from ssap_arithmetic.evidence.rules import (
    MAIN,
    Rules,
    by_length,
    comparison,
    counted_runs,
    interpretations,
    load_rules,
    measured,
    passes,
    statement,
    summary,
)
from ssap_arithmetic.study.redesign.traces_13x13 import pooled

__all__ = [
    "OWN",
    "PREDICTIONS",
    "SHARED",
    "analyse",
    "round_report",
    "write_round_report",
]

RULES = Path("configs/baseline/rules.yaml")
SHARED = "longer_length_redesign_accuracy_by_lengths"  # the main agents on the redesign's
OWN = "longer_length_accuracy_by_lengths"  # the redesign's agents on their own test problems
SHARED_ACCURACY = "longer_length_redesign_accuracy"  # the main agents' accuracy there
OWN_ACCURACY = "longer_length_accuracy"
FOREST = "variations-redesign"  # the redesign's forest (figures.yaml): the 14 comparisons'
# entries
# The paper's by-length predictions and the moment they were recorded: for each variation and L,
# the side expected higher (`expected`) and how (`kind`): "higher", the interval beyond zero; or
# "equal_or_higher", its lower end above -delta. Each holds on addition and on subtraction.
PREDICTIONS = Path("records/redesign/predictions.json")
TRACED = "13x13 view"  # the configuration whose agents' actions are traced


def round_report(
    per_run: Mapping[str, Any],
    problems: Mapping[str, Any],
    rules: Rules,
    configurations: Sequence[Mapping[str, str]],
    predictions: Mapping[str, Any],
    *,
    entries: Sequence[Mapping[str, Any]] | None = None,
    model_costs: Sequence[Mapping[str, Any]] | None = None,
    traced: str = TRACED,
    forest: ForestFigure | None = None,
) -> dict[str, Any]:
    """The redesign's report (module docstring): `configurations` are the redesign's, each with
    its level of `rules.by`; `predictions` the record of the paper's predictions (`PREDICTIONS`);
    `forest` the redesign's forest's settings (`FOREST`), from which the problems measures' kinds
    and the main configuration's table on the redesign's test problems come (none: no problems
    measures).

    Raises:
        ValueError: A configuration that isn't the main one or one of the rules' variations.
    """
    tables = problems["runs"]
    expectations = {(p["configuration"], p["split"]): (p["expected"], p["kind"])
                    for p in predictions["predictions"]}  # fmt: skip
    made: dict[str, Any] = {"configurations": [], "comparisons": [], "against_main": []}
    analysed: dict[tuple[str, str], dict[str, Any]] = {}
    paired_at: dict[tuple[str, str], list[tuple[Any, Any, int]]] = {}
    inner = rules.collections.range
    for configuration in configurations:
        level = configuration[rules.by]
        name = _named(configuration, rules)
        rows = counted_runs(per_run, rules, name, level)
        found = [measured(row, tables, rules) for row in rows]
        interpreted = interpretations(found, rules)
        stated = statement(found, interpreted, rules)
        analysed[name, level] = {"rows": rows, "found": found, "statement": stated}
        main = counted_runs(per_run, rules, MAIN, level)
        main_found = [measured(row, tables, rules) for row in main]
        main_interpreted = interpretations(main_found, rules)
        main_stated = statement(main_found, main_interpreted, rules)
        made["configurations"].append(
            {
                "configuration": name,
                "level": level,
                "statement": stated,
                "interpretations": interpreted,
                **described(rows, found, rules, level),
                "at_lengths": by_length(found, rules),
                "main_in_range": main_stated["accuracy"][inner],
            }
        )
        pairs, unpaired, missing = _seed_pairs(rows, main)
        paired_at[name, level] = pairs
        made["comparisons"].append(
            {"configuration": name, "level": level, **_compared(pairs, unpaired, missing, name)}
        )
        if entries is not None:  # the 14 comparisons, by the analysis rules
            compared = _against_main(entries, rules, name, level, rows, main, model_costs)
            if forest is not None:
                compared["measures"] = _measures(
                    entries, forest, name, level, compared["at_floor"],
                    _third_draw(main, tables, rules, forest), _values(rows, tables, rules),
                )  # fmt: skip
            if rules.share is not None and rules.share.variation == name:
                compared["share"] = share(entries, main, rules, level)
            made["against_main"].append(compared)
    made["by_length"] = _by_length(paired_at, expectations, rules)
    started = [row for row in per_run["rows"]  # every run started, counted or not
               if any(row["configuration"] == dict(c) for c in configurations)]  # fmt: skip
    made["runs"] = run_rows({"rows": started}, analysed, rules)
    made["tested_before_predictions"] = _tested_before(analysed, predictions["recorded"])
    levels = sorted({configuration[rules.by] for configuration in configurations})
    made["accounting"] = accounting({"rows": started}, rules, levels)
    made["main_redesign"] = {
        level: _main_redesign(counted_runs(per_run, rules, MAIN, level), tables, rules, forest)
        for level in levels
    }
    made["traces"] = [  # each traced agent's summary, and their pool
        {
            "configuration": name,
            "level": level,
            "agents": [
                {"id": row["id"], "run": row["run"], "by_length": row["traces_13x13"],
                 "mismatches": len(row.get("traces_13x13_mismatches") or [])}
                for row in held["rows"]
                if row.get("traces_13x13") is not None
            ],
            "pooled": pooled(
                [row["traces_13x13"] for row in held["rows"] if row.get("traces_13x13")]
            ),
        }
        for (name, level), held in analysed.items()
        if name == traced
    ]  # fmt: skip
    hours = [c["hours"]["total"] for c in made["configurations"] if c["hours"]["total"] is not None]
    made["hours"] = sum(hours) if hours else None
    made["holdout"] = holdout_results(analysed, rules)
    return made


def _tested_before(
    analysed: Mapping[tuple[str, str], Mapping[str, Any]], recorded: str
) -> dict[str, Any]:
    """How many counted runs ended before the predictions were recorded (module docstring),
    of how many, in all and by configuration."""
    moment = datetime.fromisoformat(recorded)
    by_configuration: dict[str, dict[str, int]] = {}
    for (name, _), held in analysed.items():
        counts = by_configuration.setdefault(name, {"count": 0, "of": 0})
        for row in held["rows"]:
            end = row.get("ended")
            counts["of"] += 1
            counts["count"] += int(end is not None and datetime.fromisoformat(end) < moment)
    return {
        "count": sum(counts["count"] for counts in by_configuration.values()),
        "of": sum(counts["of"] for counts in by_configuration.values()),
        "by_configuration": by_configuration,
    }


def write_round_report(made: Mapping[str, Any], results: str | Path) -> dict[str, Any]:
    """Write the redesign's report into `results` (module docstring); what was written, as
    {"report": ...}.

    Raises:
        ValueError: A main partner without its shared result, naming them; nothing is written.
    """
    missing = [m for c in made["comparisons"] for m in c["missing"]]
    if missing:
        raise ValueError(
            f"the main configuration's {', '.join(missing)} have no result on the redesign's test "
            "problems: run "
            "`python -m ssap_arithmetic.study.redesign test-main-agents`, then "
            "`ssap-arithmetic records`; no report is written until every pair has both sides"
        )
    folder = Path(results)
    (folder / "report").mkdir(parents=True, exist_ok=True)
    csv_text = as_csv(made["runs"])
    (folder / "report" / "redesign-runs.csv").write_text(csv_text, encoding="utf-8")
    text = json.dumps(made, indent=1, ensure_ascii=False) + "\n"
    (folder / "report" / "redesign.json").write_text(text, encoding="utf-8")
    return {"report": dict(made)}


def analyse(analysis_file: str | Path) -> dict[str, Any]:
    """The redesign's report from its analysis file (configs/redesign/analysis.yaml): the
    per-run records and problems file `records` wrote in its results, the analysis rules file,
    the redesign's design and the record of the predictions (`PREDICTIONS`); with its model
    costs, one file or several (`load_model_costs`), and its figures file's forest settings
    (`FOREST`), from which the problems measures' kinds come. What was written.

    Raises:
        ValueError: As `round_report` and `write_round_report`.
    """
    analysis = load_analysis(analysis_file)
    results = Path(analysis.results)
    per_run = json.loads((results / "per-run-records.json").read_text(encoding="utf-8"))
    problems = json.loads((results / "problems.json").read_text(encoding="utf-8"))
    configurations = load_design(analysis.design).configurations()
    predictions = json.loads(PREDICTIONS.read_text(encoding="utf-8"))
    forest = results / "figures" / f"{FOREST}.json"  # the 14 comparisons', `analyse` wrote them
    entries = json.loads(forest.read_text(encoding="utf-8"))["rows"] if forest.is_file() else None
    settings: ForestFigure | None = None
    if analysis.figures is not None:
        figure = load_figures(analysis.figures).figures[FOREST]
        assert isinstance(figure, ForestFigure)
        settings = figure
    made = round_report(
        per_run, problems, load_rules(RULES), configurations, predictions,
        entries=entries, model_costs=load_model_costs(analysis), forest=settings,
    )  # fmt: skip
    return write_round_report(made, results)


def _named(configuration: Mapping[str, str], rules: Rules) -> str:
    """The rules' name of a configuration: main, or the variation whose levels it has."""
    levels = {factor: level for factor, level in configuration.items() if factor != rules.by}
    for name in rules.names():
        if rules.levels(name) == levels:
            return name
    raise ValueError(f"{levels} is neither the main configuration nor one of the variations")


def _seed_pairs(
    rows: Sequence[Mapping[str, Any]], main: Sequence[Mapping[str, Any]]
) -> tuple[list[tuple[Any, Any, int]], list[int], list[str]]:
    """The redesign's runs `rows` with the main configuration's `main`, paired by seed (module
    docstring): each pair's accuracy at each L on the shared test problems, main's then the
    redesign's, and its run; the runs no main run shares a seed with; the main partners without
    the shared result."""
    partners = {row["seed"]: row for row in main}
    pairs, unpaired, missing = [], [], []
    for row in rows:
        partner = partners.get(row["seed"])
        if partner is None:
            unpaired.append(row["run"])
            continue
        if partner[SHARED] is None:
            missing.append(partner["id"])
            continue
        pairs.append((value_at(partner[SHARED]), value_at(row[OWN]), row["run"]))
    return pairs, unpaired, missing


def _compared(
    pairs: Sequence[tuple[Any, Any, int]], unpaired: list[int], missing: list[str], name: str
) -> dict[str, Any]:
    """The per-length comparison of the redesign's runs with the main configuration's, over
    their seed pairs: at each L both have, the mean difference, main less the redesign's, its
    t-interval and its direction."""
    lengths: list[dict[str, Any]] = []
    for length in sorted({L for m, r, _ in pairs for L in m if L in r}):
        interval = paired(
            [m[length] - r[length] for m, r, _ in pairs if length in m and length in r]
        )
        direction = None
        if interval.low is not None and interval.high is not None:
            direction = "main" if interval.low > 0 else (name if interval.high < 0 else None)
        lengths.append(
            {"split": length, "n": interval.n, "estimate": interval.estimate,
             "low": interval.low, "high": interval.high, "direction": direction}
        )  # fmt: skip
    return {
        "pairs": [run for _, _, run in pairs],
        "unpaired": unpaired,
        "missing": missing,
        "lengths": lengths,
    }


def _against_main(
    entries: Sequence[Mapping[str, Any]],
    rules: Rules,
    name: str,
    level: str,
    rows: Sequence[Mapping[str, Any]],
    main: Sequence[Mapping[str, Any]],
    costs: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Any]:
    """One of the redesign's 14 comparisons: `evidence.rules`'s `comparison`, from the
    redesign's forest; at floor (both configurations' mean longer-length accuracy below delta),
    flagged with none, as the main agents have no in-range accuracy on the redesign's test
    problems."""
    means = [
        _mean([row.get(field) for row in held])
        for held, field in ((main, SHARED_ACCURACY), (rows, OWN_ACCURACY))
    ]
    if all(mean is not None and mean < rules.delta for mean in means):
        return {
            "variation": name, "level": level, "at_floor": True, "means": means,
            "difference": {"estimate": None, "low": None, "high": None, "n": 0},
            "direction": None, "holds": None, "operations": None,
        }  # fmt: skip
    compared = comparison(entries, rules, name, level, _operations(costs, rules, name, level))
    compared["at_floor"] = False
    return compared


_KINDS = {  # a problems measure's kind: the column over correct problems it reads
    "efficiency": "efficiency_if_correct",
    "agreement": "agreement_if_correct",
    "steps": "steps",
}


def _values(
    rows: Sequence[Mapping[str, Any]], tables: Mapping[str, Any], rules: Rules
) -> dict[str, dict[str, Any]]:
    """A configuration's value of each problems measure on `rules.collections.beyond` (module
    docstring): over its runs `rows` with at least `rules.at_least` correct uniform-sample
    problems there, each run's mean over its own; with how many qualify, of all."""
    held: dict[str, list[float]] = {kind: [] for kind in (*_KINDS, "workspace_steps")}
    for row in rows:
        table = tables.get(row["id"], {}).get(rules.collections.beyond)
        if table is None:
            continue
        found = {kind: over_correct(table, column, group=rules.group)
                 for kind, column in _KINDS.items()}  # fmt: skip
        if found["steps"][1] < rules.at_least:
            continue
        noop, _ = over_correct(table, "steps_noop", group=rules.group)
        steps = found["steps"][0]
        values = {kind: value for kind, (value, _) in found.items()}
        values["workspace_steps"] = None if steps is None or noop is None else steps - noop
        for kind, value in values.items():
            if value is not None:
                held[kind].append(value)
    return {
        kind: {**summary(values, (0.0, 1.0) if kind == "agreement" else None),
               "qualify": len(values), "of": len(rows)}
        for kind, values in held.items()
    }  # fmt: skip


def _third_draw(
    main: Sequence[Mapping[str, Any]],
    tables: Mapping[str, Any],
    rules: Rules,
    forest: ForestFigure,
) -> dict[str, dict[str, Any]]:
    """The main configuration's values (`_values`) on the redesign's test problems: each of its
    runs' tables read as the forest reads them (its `finals` for the main configuration)."""
    return _values(main, _retabled(tables, main, forest.finals.get(MAIN)), rules)


def _main_redesign(
    main: Sequence[Mapping[str, Any]],
    tables: Mapping[str, Any],
    rules: Rules,
    forest: ForestFigure | None,
) -> dict[str, Any]:
    """The main configuration's results on the redesign's test problems on one operation: its
    accuracy, its accuracy at each L, and with the forest its problems measures."""
    shared = [row for row in main if row.get(SHARED_ACCURACY) is not None]
    at: dict[int, list[float]] = {}
    for row in main:
        for length, value in value_at(row.get(SHARED) or {}).items():
            at.setdefault(length, []).append(value)
    made: dict[str, Any] = {
        "accuracy": summary([row[SHARED_ACCURACY] for row in shared], (0.0, 1.0)),
        "at": {length: summary(at[length], (0.0, 1.0)) for length in sorted(at)},
    }
    if forest is not None:
        made.update(_third_draw(main, tables, rules, forest))
    return made


def _measures(
    entries: Sequence[Mapping[str, Any]],
    forest: ForestFigure,
    name: str,
    level: str,
    floor: bool,
    main: Mapping[str, dict[str, Any]],
    own: Mapping[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """The problems measures of one of the 14 comparisons: each entry of the forest's row
    `name` on `level` whose measure reads problems, with its kind; the forest's estimate and
    interval with two or more pairs used and not at floor; otherwise none, and each
    configuration's value (`main` on the redesign's test problems, `own` the variation's)."""
    kinds = {panel: m.problems for panel, m in forest.panels.items() if m.problems is not None}
    for extra in forest.extra.get(name, {}).values():
        kinds.update({measure: m.problems for measure, m in extra.items() if m.problems})
    made = []
    for entry in entries:
        if (entry["row"], entry["marker"]) != (name, level) or entry["measure"] not in kinds:
            continue
        kind = kinds[entry["measure"]]
        used = len(entry["pairs"])
        measure: dict[str, Any] = {"measure": entry["measure"], "kind": kind, "n": used,
                                   "left_out": entry["left_out"]}  # fmt: skip
        if used >= 2 and not floor:
            measure.update({key: entry[key] for key in ("estimate", "low", "high")})
        else:
            measure.update({"estimate": None, "low": None, "high": None,
                            "values": {"main": main[kind], "variation": own[kind]}})  # fmt: skip
        made.append(measure)
    return made


def _mean(values: Sequence[float | None]) -> float | None:
    given = [value for value in values if value is not None]
    return statistics.fmean(given) if given else None


def _by_length(
    paired_at: Mapping[tuple[str, str], Sequence[tuple[Any, Any, int]]],
    expectations: Mapping[tuple[str, int], tuple[str, str]],
    rules: Rules,
) -> dict[str, Any]:
    """The by-length tests: each prediction on each level of its variation, over the seed pairs
    at its L: both sides' mean accuracies, at floor when both lie below delta, the mean
    difference with its t-interval, and whether the prediction holds."""
    tests: list[dict[str, Any]] = []
    for (name, level), pairs in paired_at.items():
        for (expected_name, length), (side, kind) in expectations.items():
            if expected_name != name:
                continue
            held = [(m[length], r[length]) for m, r, _ in pairs if length in m and length in r]
            differences = [m - r for m, r in held]
            means = {"main": _mean([m for m, _ in held]), "variation": _mean([r for _, r in held])}
            floor = all(mean is not None and mean < rules.delta for mean in means.values())
            interval = paired(differences) if differences else None
            low, high = (None, None) if interval is None else (interval.low, interval.high)
            holds = None
            if low is not None and high is not None:
                if side == "variation":
                    holds = bool(high < 0)
                elif kind == "higher":
                    holds = bool(low > 0)
                else:
                    holds = passes(low, rules.delta)
            test = {
                "configuration": name, "level": level, "split": length, "expected": side,
                "kind": kind, "n": len(differences), "means": means, "at_floor": floor,
                "estimate": None if interval is None else interval.estimate,
                "low": low, "high": high, "holds": holds,
            }  # fmt: skip
            tests.append(test)
    return {"tests": tests}
