"""The analysis file, the runs' curves and their problems: what the `records` and `analyse`
commands read, and the curves and problems files the records command writes beside the per-run
records.

    design: configs/baseline/design.yaml         # its factors' levels give the figures' order
    ledgers: [records/baseline/ledger]
    runs: records/collected          # collected runs, or a launch's outputs
    per_run_records: configs/per-run-records.yaml   # their fields
    tables: configs/baseline/tables.yaml    # optional (evidence.analysis)
    figures: configs/baseline/figures.yaml  # optional (evidence.figures)
    rules: configs/baseline/rules.yaml      # optional (evidence.rules)
    results: outputs/analysis/baseline   # per-run-records.json, curves.json, tables.json, figures/
    problems: {finals: [...], descriptors: [...], measurements: [...]}   # optional (collect)

`load_analysis` checks the file and loads the per-run records', tables', figures' and rules'
settings, so a bad one is refused before anything is written. `gather_curves` gives every ledger
entry's validation curve: its run's `curves` document when the run is collected, else the curve
computed from its whole output (`evidence.collect.curves`), the same either way; a run that
isn't here has none. `gather_problems` gives every counted run's per-problem table for each
final `problems` names, by entry id: the collected run's `problems/final-<name>`, or the table
made from a whole run's final (`evidence.collect.problems_table`), the same either way; a
counted run without one is refused. Each holdout result `problems.holdouts` names is held the
same way, under its name, for the runs that have it, and no run is refused for lacking it. Each
double-limit result `problems.double_limit` names is held likewise, under
`double-limit-<name>`, for the runs that have it (a run none of whose problems reached the step
limit has none). `gather_stored` gives every counted run's stored parameter sets' summaries
(`stored/<stage>`, src/ssap_arithmetic/study/stored_checkpoints.py), in order of their episodes,
for the runs that have any, and lists under `missing` each such run that lacks a set for one of
its validations (a test of them not yet collected): the report then treats it as having none,
so the reporting choices on stored sets are unresolved rather than read from part of it.
`build_results` writes the per-run records, the curves, the stored sets (`stored.json`:
`{"runs": {entry id: [set, ...]}}`) and, when `problems` is declared, the problems file
(`{"runs": {entry id: {final: table}}}`), which is gathered first, so a refusal writes nothing;
`analyse_results` the tables, from the per-run records alone.

**The report.** With `rules`, `analyse_results` also writes the paper's tables
(`evidence.report`: `report/*.json` and `report/runs.csv`), from the per-run records, the
problems file, the stored sets' file and the figure the rules name for their comparisons; with
holdout results there, the first holdout's table too. The rules are checked against the figures
file and the per-run records with everything else, before anything is written.

**The figures.** With `figures`, `analyse_results` also writes, for each figure of the figures
file, `figures/<name>.json` (its data, `evidence.figures.figure_data`: every point, mean and
interval it shows), `.pdf` and `.png` (`evidence.drawing`), from the per-run records, the curves
and, when it was built, the problems file. Every figure is checked before anything is written,
and the data file is written whole, so the same per-run records, curves and problems give the
same bytes.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ssapling.core import load_config, setting, validate_settings
from ssapling.data import RecordStore

from .analysis import analyse, load_tables
from .collect import curves, problems_table
from .design import load_design
from .figures import check_figure, figure_data, load_figures
from .launchfile import Problems
from .ledger import entries
from .per_run_records import build, load_per_run_records
from .report import report, write_report
from .rules import check_rules, load_rules

__all__ = [
    "Analysis",
    "analyse_results",
    "build_results",
    "gather_curves",
    "gather_problems",
    "gather_stored",
    "load_analysis",
    "load_model_costs",
]

_DONE = ("completed", "phase_budget")


@dataclass(frozen=True)
class Analysis:
    """An analysis file's contents (module docstring)."""

    design: str = setting(min_length=1, description="The design file.")
    ledgers: list[str] = setting(min_length=1, description="The ledger folders, merged.")
    runs: str = setting(
        min_length=1, description="The runs' folder: <runs>/<entry id>, collected or whole."
    )
    per_run_records: str = setting(min_length=1, description="The per-run records' fields file.")
    results: str = setting(min_length=1, description="The folder the results are written to.")
    tables: str | None = setting(None, description="The tables' settings file, or none.")
    figures: str | None = setting(None, description="The figures file (evidence.figures), or none.")
    rules: str | None = setting(None, description="The rules file (evidence.rules), or none.")
    problems: Problems | None = setting(
        None, description="The per-problem tables the problems file holds (the launch file's)."
    )
    model_costs: str | list[str] | None = setting(
        None,
        description=(
            "The model costs' rows (src/ssap_arithmetic/study/model_costs.py's output), for "
            "the ratio of floating-point operations: one file, or several "
            "whose rows are read in the order named; or none."
        ),
    )
    second_stage: dict[str, int] | None = setting(
        None,
        description=(
            "Each variation's first run of the second stage, for the second-stage check; or none."
        ),
    )
    rounds: dict[str, int] | None = setting(
        None,
        description=(
            "Each ledger folder's round, for the per-run records' `round` column; every "
            "ledger, and only the ledgers, named. None: no such column."
        ),
    )

    def validate(self) -> None:
        if self.rounds is not None:
            named = {Path(ledger) for ledger in self.rounds}
            if named != {Path(ledger) for ledger in self.ledgers}:
                raise ValueError(
                    f"rounds names {', '.join(sorted(self.rounds))} but the ledgers are "
                    f"{', '.join(self.ledgers)}: rounds names each ledger, and only the ledgers"
                )


def load_model_costs(analysis: Analysis) -> list[dict[str, Any]] | None:
    """The rows of the analysis file's model costs, every file's joined in the order named;
    None when it names none."""
    if analysis.model_costs is None:
        return None
    named = (
        [analysis.model_costs] if isinstance(analysis.model_costs, str) else analysis.model_costs
    )
    rows: list[dict[str, Any]] = []
    for path in named:
        rows += json.loads(Path(path).read_text(encoding="utf-8"))
    return rows


def load_analysis(path: str | Path) -> Analysis:
    """The analysis file at `path`, its per-run records', tables', figures' and rules' settings
    checked too.

    Raises:
        ConfigError: The file or one of its settings files is malformed, naming the problem.
    """
    analysis = validate_settings(Analysis, load_config(Path(path)))
    load_design(Path(analysis.design))
    load_per_run_records(analysis.per_run_records)
    if analysis.tables is not None:
        load_tables(analysis.tables)
    if analysis.figures is not None:
        load_figures(analysis.figures)
    if analysis.rules is not None:
        load_rules(analysis.rules)
    return analysis


def gather_curves(ledgers: Sequence[Path], runs: Path) -> dict[str, Any]:
    """Every entry's validation curve, with its configuration, run and whether it is counted
    (module docstring)."""
    found = []
    for entry in entries(*[Path(ledger) for ledger in ledgers if Path(ledger).is_dir()]):
        store = Path(runs) / entry["id"]
        points: list[Any] = []
        if (store / "manifest.json").is_file():
            points = _points(RecordStore(store))
        found.append(
            {
                "id": entry["id"],
                "configuration": entry["configuration"],
                "run": entry["run"],
                "counted": entry["status"] in _DONE and entry["invalidation"] is None,
                "points": points,
            }
        )
    return {"runs": found}


def gather_problems(ledgers: Sequence[Path], runs: Path, problems: Problems) -> dict[str, Any]:
    """Every counted run's per-problem tables, by entry id then final (module docstring).

    Raises:
        ValueError: A counted run has no table for a declared final, naming both; or, for a run
            read whole, a declared column none of the final's problems has.
    """
    found: dict[str, Any] = {}
    for entry in entries(*[Path(ledger) for ledger in ledgers if Path(ledger).is_dir()]):
        if entry["status"] not in _DONE or entry["invalidation"] is not None:
            continue
        store = Path(runs) / entry["id"]
        opened = RecordStore(store) if (store / "manifest.json").is_file() else None
        names = opened.document_names() if opened is not None else []
        tables = {}
        for final in problems.finals:
            if opened is not None and f"problems/final-{final}" in names:
                tables[final] = opened.load_document(f"problems/final-{final}")
            elif opened is not None and "curves" not in names and f"results/final-{final}" in names:
                whole = opened.load_document(f"results/final-{final}")
                tables[final] = problems_table(whole, final, problems)
            else:
                raise ValueError(
                    f"the counted run {entry['id']} has no problems table for the final {final!r}"
                )
        for name in problems.later:  # where the run has it
            if opened is not None and f"problems/final-{name}" in names:
                tables[name] = opened.load_document(f"problems/final-{name}")
            elif opened is not None and "curves" not in names and f"results/final-{name}" in names:
                whole = opened.load_document(f"results/final-{name}")
                tables[name] = problems_table(whole, name, problems)
        later = list(problems.holdouts)
        later += [f"double-limit-{name}" for name in problems.double_limit]
        for name in later:  # there once the run has the result: never refused
            if opened is not None and f"problems/{name}" in names:
                tables[name] = opened.load_document(f"problems/{name}")
            elif opened is not None and "curves" not in names and f"results/{name}" in names:
                tables[name] = problems_table(
                    opened.load_document(f"results/{name}"),
                    name,
                    problems,
                    part=name.startswith("double-limit-"),
                )
        found[entry["id"]] = tables
    return {"runs": found}


def _points(opened: RecordStore) -> list[Any]:
    """A run's validation curve's points: its collected `curves`, or computed from its whole
    output (module docstring)."""
    if "curves" in opened.document_names():
        points: list[Any] = opened.load_document("curves")["points"]
        return points
    return list(curves(opened)["points"])


def gather_stored(ledgers: Sequence[Path], runs: Path) -> dict[str, Any]:
    """Every counted run's stored parameter sets' summaries, by entry id, in order of their
    episodes (module docstring); a run with none isn't listed. Under `missing`, when there is
    any, each run with sets that lacks one for an evaluation its curve has of the sets'
    validation test, with those evaluations' episodes."""
    found: dict[str, Any] = {}
    missing: dict[str, list[int]] = {}
    for entry in entries(*[Path(ledger) for ledger in ledgers if Path(ledger).is_dir()]):
        store = Path(runs) / entry["id"]
        counted = entry["status"] in _DONE and entry["invalidation"] is None
        if not counted or not (store / "manifest.json").is_file():
            continue
        opened = RecordStore(store)
        sets = [
            opened.load_document(name)
            for name in opened.document_names()
            if name.startswith("stored/")
        ]
        if not sets:
            continue
        found[entry["id"]] = sorted(sets, key=lambda held: held["episodes"])
        assessments = {held["aggregate"].partition(".")[0] for held in sets}
        have = {held["episodes"] for held in sets}
        lacking = sorted(
            {
                point["episodes"]
                for point in _points(opened)
                if point["assessment"] in assessments and point["episodes"] not in have
            }
        )
        if lacking:
            missing[entry["id"]] = lacking
    return {"runs": found, **({"missing": missing} if missing else {})}


def build_results(analysis: Analysis) -> dict[str, Path]:
    """Write the per-run records (`per_run_records.build`), the curves, the stored sets and,
    when the analysis declares `problems`, the problems file into `results`; their paths.

    Raises:
        ValueError: As the per-run records' builder: a counted run lacks a document, or two
            disagree. As `gather_problems`, before anything is written.
    """
    results = Path(analysis.results)
    ledgers = [Path(ledger) for ledger in analysis.ledgers]
    runs_problems = None
    if analysis.problems is not None:
        runs_problems = gather_problems(ledgers, Path(analysis.runs), analysis.problems)
    written = {
        "per_run_records": results / "per-run-records.json",
        "curves": results / "curves.json",
    }
    rounds = (
        None
        if analysis.rounds is None
        else {Path(ledger): number for ledger, number in analysis.rounds.items()}
    )
    build(
        load_per_run_records(analysis.per_run_records),
        ledgers,
        outputs=Path(analysis.runs),
        path=written["per_run_records"],
        rounds=rounds,
    )
    _write(written["curves"], gather_curves(ledgers, Path(analysis.runs)))
    written["stored"] = results / "stored.json"
    _write(written["stored"], gather_stored(ledgers, Path(analysis.runs)))
    if runs_problems is not None:
        written["problems"] = results / "problems.json"
        _write(written["problems"], runs_problems)
    return written


def analyse_results(analysis: Analysis) -> list[Path]:
    """Write the tables and every figure from the per-run records, curves and problems in
    `results`; the files written. Every figure is checked first, so a bad one writes nothing.

    Raises:
        FileNotFoundError: The per-run records or curves haven't been built (the records
            command).
        ValueError: A figure the design and per-run records can't give (`check_figure`); a
            contrast or value the per-run records can't give (the tables); a figure's data that
            can't be made (`figure_data`), naming where.
    """
    results = Path(analysis.results)
    for name in ("per-run-records.json", "curves.json"):
        if not (results / name).is_file():
            raise FileNotFoundError(
                f"{results / name} isn't built yet: run the records command first"
            )
    per_run = json.loads((results / "per-run-records.json").read_text(encoding="utf-8"))
    runs_curves = json.loads((results / "curves.json").read_text(encoding="utf-8"))
    design = load_design(Path(analysis.design))
    factors = design.factors
    problems = None
    if (results / "problems.json").is_file():
        problems = json.loads((results / "problems.json").read_text(encoding="utf-8"))
    stored = None  # the stored parameter sets, for the figures that read them
    if (results / "stored.json").is_file():
        stored = json.loads((results / "stored.json").read_text(encoding="utf-8"))
    file = load_figures(analysis.figures) if analysis.figures is not None else None
    figures = {} if file is None else file.figures
    for name, figure in figures.items():
        assert file is not None
        check_figure(name, figure, file, per_run, factors, problems=problems is not None)
    rules = load_rules(analysis.rules) if analysis.rules is not None else None
    if rules is not None:
        if problems is None:
            raise ValueError(
                "the rules read each run's problems: declare `problems` in the analysis "
                "file and run the records command"
            )
        check_rules(rules, file, per_run, factors)
    # Every figure's data before anything is written: a figure that can't be made writes nothing.
    made = {}
    for name, figure in figures.items():
        assert file is not None
        made[name] = figure_data(
            figure, file, per_run, runs_curves, problems, factors, stored=stored
        )
    # Every figure laid out before anything is written: a name the labels lack writes nothing,
    # and every such name of every figure is named.
    canvases = {}
    if figures:
        from .drawing import MissingLabelsError, drawn

        lacking = []
        for name, figure in figures.items():
            assert file is not None
            try:
                canvases[name] = drawn(figure, made[name], file)
            except MissingLabelsError as missing:
                lacking.append(f"figure {name!r}: {missing}")
        if lacking:
            raise ValueError("; ".join(lacking))
    written = []
    if rules is not None:
        assert problems is not None
        made_report = report(
            per_run,
            problems,
            stored or {"runs": {}},
            made[rules.comparisons]["rows"],
            rules,
            factors,
            designed=design.configurations(),
            model_costs=load_model_costs(analysis),
            second_stage=analysis.second_stage,
        )
        written += write_report(results, made_report, rules)
    if analysis.tables is not None:
        analyse(per_run, load_tables(analysis.tables), tables=results / "tables.json")
        written.append(results / "tables.json")
    if figures:
        from .drawing import save

        for name in figures:
            stem = results / "figures" / name
            paths = [stem.with_name(f"{name}.{suffix}") for suffix in ("json", "pdf", "png")]
            _write(paths[0], made[name])
            save(canvases[name], paths[1:])
            written += paths
    return written


def _write(path: Path, contents: Mapping[str, Any]) -> None:
    """Replace the file at `path` whole: write it beside, then rename it into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    beside = path.with_name(f"{path.name}.tmp")
    beside.write_bytes((json.dumps(contents, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    beside.replace(path)
