"""The paper's hyperparameter search.

Each setting runs once on multiplication and once on division, as declared but for at most
60,000 problems, all with seed 11. A setting's score is its mean validation accuracy over its last
three evaluations and both operations; a diverged run scores zero. D1, the staged curriculum,
which reaches only its first stages in that length, is scored on the furthest stage its runs
reach, by that stage's own accuracy (D1's score, below). Among
the main configuration's settings within delta of the best score, the search selects the one with
the fewest parameters and then the lowest rate; all four operations share it. Each variation then
takes, among its rates within delta of its best, the one nearest the main configuration's on a
logarithmic scale. When a configuration's best-scoring rate lies at an end of the range, the
search runs it once more at 3e-5 or 3e-3, the main configuration at its best-scoring width and
depth, and repeats the selection.

**The run** (`search_run`, the launch files' factory). A search run is the paper's run function
(src/ssap_arithmetic/study/run.py) on the paper's run settings (run.yaml), with search.yaml's
`run` over them: the limit of 60,000 problems, `validation` (the whole validation set) added to
every unit's validation, and one test (the same set). A search design names no configuration
file, so its runs carry no rate: the design's `learning_rate`, `width` and `blocks` factors set
the model's rate, width and working-memory blocks through `levels`. Everything else is as
declared: the protocol, the stopping rule, the batch construction, the view, the utterances and
the latents. A variation's width and blocks are the level `selected`: the main configuration's
selected ones, read from its selection record; until that is written, a variation's run is
refused.

**The designs.** `main.yaml` is the main configuration's grid (36 runs), `variations.yaml` each
variation's three rates at the selected width and blocks (42), and `edge-rates.yaml` every run an
edge rate could need (52), of which only those `plan` names are ever run. All three share one
ledger, one outputs folder and one collected folder; every run has seed 11.

**The score** (`run_score`, `scores`). A run's score is the mean of its last three values of
`validation.exact_equal` (all of them, if it has fewer), or 0 if it diverged (its ledger
outcome); a setting's score is the mean of its two runs' scores.

**D1's score** (`stage_values`, `staged_scores`). A configuration in `staged` (D1, the staged
curriculum) is scored otherwise: each evaluation belongs to the unit whose training problems
include it (the run's `stages` document), and a unit's values are its `select` aggregate's. On
each operation, the furthest stage is the latest unit any run not diverged evaluated; a run there
scores the mean of its last three values there, a diverged one 0, any other is not scored, nor is
a setting with an unscored run. The furthest stage is taken over the settings considered: the
grid's for the best and the edge rate, with the edge rate's for the selection. The record lists
unscored settings too. When no setting is scored (one rate ahead on multiplication, another on
division), the paper gives no rule: the configuration's progress says so (`unscored`), nothing
more is due or selected for it, and the others go on.

**The selection** (`choose_main`, `choose_rate`, `edge_rate_for`), each a pure function of the
scores:

- the best-scoring setting is the highest score's; an exact tie goes to the one the selection's
  own order puts first;
- "within `delta`" includes a score exactly `delta` below the best, and neither it nor a tie
  turns on floating-point rounding (`_ROUNDING`);
- an edge rate is due when the best-scoring setting's rate is the lowest or highest of `rates`:
  the same setting at `edge_rates`' rate for it (3e-5 below 1e-4, 3e-3 above 1e-3), once;
- the main configuration: among its settings (the edge rate's included) whose score is within
  `delta` of the best, the fewest parameters, then the lowest rate;
- a variation: among its rates within `delta` of its best, the one nearest the main
  configuration's selected rate on a logarithmic scale; an exact tie in distance goes to the
  lower rate.

**The steps** (`plan`, `select`; `python -m ssap_arithmetic.study.search`). `plan` reads the
ledger and the collected runs and says what is due: the runs to train, by launch file (never one
that is running), which the command's `train` trains, or that a selection can be recorded. A run
with two done entries is refused until one is invalidated: the search runs each setting once.
`select` records each selection that is complete, once, as `records/<configuration>.json`: every
setting's score and runs, the best, the edge rate, the eligible settings, the selected one, the
number of runs and the GPU-hours (each run ran alone on its GPU, so its wall-clock hours).
"""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

from ssapling.core import load_config, setting, validate_settings
from ssapling.data import RecordStore

from ssap_arithmetic.evidence.design import Design, Run
from ssap_arithmetic.evidence.ledger import entries
from ssap_arithmetic.evidence.status import status
from ssap_arithmetic.study.run import CONFIGURATION_KEY, PaperRun, paper_run
from ssap_arithmetic.study.run import SETTINGS as RUN

__all__ = [
    "MAIN",
    "SELECTED",
    "SETTINGS",
    "SearchRun",
    "SearchSettings",
    "choose_main",
    "choose_rate",
    "differences",
    "edge_rate_for",
    "load_search",
    "parameters",
    "plan",
    "results",
    "run_score",
    "scores",
    "search_run",
    "select",
    "stage_values",
    "staged_scores",
    "table",
]

SETTINGS = Path("configs/search/search.yaml")
MAIN = "main"  # the main configuration's name in `configurations`
SELECTED = "selected"  # the level of width and blocks a variation's runs have
_SIZE = ("width", "blocks")
_SEARCHED = (*_SIZE, "learning_rate")
_DIVERGED = "diverged"
_ROUNDING = 1e-9  # far below any real difference between two scores, far above float error

Setting = tuple[str, str, str]  # (width, blocks, learning rate), as the design's levels


@dataclass(frozen=True)
class SearchSettings:
    """search.yaml's contents, checked."""

    run: dict[str, Any] = setting(
        description="The search's run settings, over the paper's (run.yaml): the limit, the "
        "extra validation, the test, and no per-configuration rates."
    )
    levels: dict[str, dict[str, dict[str, Any]]] = setting(
        description="The searched factors' levels as model settings: {factor: {level: {...}}}."
    )
    configurations: dict[str, dict[str, str]] = setting(
        min_length=1,
        description="Each searched configuration, by name: the levels that set it apart from "
        "the others. `main` is the main configuration.",
    )
    rates: list[str] = setting(
        min_length=2, description="The learning rates every configuration searches, lowest first."
    )
    edge_rates: dict[str, str] = setting(
        description="The rate run once more when the best lies at an end: {end rate: rate}."
    )
    delta: float = setting(ge=0, description="The margin within which a setting is eligible.")
    evaluations: int = setting(ge=1, description="The last evaluations a score averages.")
    score: str = setting(min_length=1, description="The validation aggregate scored: ROLE.NAME.")
    designs: dict[str, str] = setting(
        description="The design files: main, variations and edge_rates."
    )
    launch: dict[str, str] = setting(
        description="The launch file of each design, by the design's name."
    )
    ledger: str = setting(min_length=1, description="The search's ledger folder.")
    collected: str = setting(min_length=1, description="The search's collected runs.")
    records: str = setting(min_length=1, description="Where the selection records are written.")
    staged: list[str] = setting(
        default_factory=list,
        description="The configurations scored on the furthest stage their rates reach (D1).",
    )

    def validate(self) -> None:
        problems = []
        if MAIN not in self.configurations:
            problems.append(f"configurations has no {MAIN!r}, the main configuration")
        ends = {self.rates[0], self.rates[-1]} if self.rates else set()
        if set(self.edge_rates) != ends:
            problems.append(
                f"edge_rates gives a rate for each end of the range ({', '.join(sorted(ends))}); "
                f"it has {', '.join(sorted(self.edge_rates)) or 'none'}"
            )
        if sorted(self.designs) != ["edge_rates", "main", "variations"]:
            problems.append("designs names main, variations and edge_rates")
        if sorted(self.launch) != sorted(self.designs):
            problems.append("launch names each design's launch file")
        role, dot, name = self.score.partition(".")
        if not (role and dot and name):
            problems.append(f"score is ROLE.NAME, a validation aggregate; got {self.score!r}")
        if problems:
            raise ValueError("; ".join(problems))


def load_search(path: Path = SETTINGS) -> SearchSettings:
    """The search's settings, from `path` (search.yaml by default).

    Raises:
        ConfigError: The settings are malformed, naming every problem.
    """
    return validate_settings(SearchSettings, load_config(Path(path)))


# The run


class SearchRun:
    """The search's run function (module docstring): `run(planned, sub_seeds, output)`.

    Args:
        settings: `run`, the paper's run settings (a file or a mapping; run.yaml by default), and
            `search`, the search's settings file (search.yaml by default).
        device: The device the paper's run function runs on; None: the model's own.
        workers: The paper's run function's workers; None: the settings'.
    """

    def __init__(
        self,
        settings: Mapping[str, Any],
        *,
        device: str | None = None,
        workers: int | None = None,
    ) -> None:
        given = settings.get("run", str(RUN))
        self.base = dict(load_config(Path(given)) if isinstance(given, str) else given)
        self.search = load_search(Path(settings.get("search", SETTINGS)))
        self.device, self.workers = device, workers

    def paper(self, planned: Run) -> PaperRun:
        """The paper's run function for `planned`, with the search's settings over the
        paper's, and the level `selected` of width and blocks mapped to the main configuration's
        selected ones.

        Raises:
            ValueError: The run's width or blocks is `selected`, and the main
                configuration's selection isn't recorded yet.
        """
        levels = {**self.base.get("levels", {}), **self.search.levels}
        if SELECTED in (planned.configuration.get(factor) for factor in _SIZE):
            record = Path(self.search.records) / f"{MAIN}.json"
            if not record.is_file():
                raise ValueError(
                    "this run's width and blocks are the main configuration's selected "
                    f"ones, and its selection isn't recorded yet ({record}): run the main "
                    "grid, then `python -m ssap_arithmetic.study.search select`"
                )
            chosen = json.loads(record.read_text(encoding="utf-8"))["selected"]
            levels = {
                **levels,
                **{f: {**levels[f], SELECTED: levels[f][chosen[f]]} for f in _SIZE},
            }
        given = {**self.base, **self.search.run, "levels": levels}
        return paper_run(given, device=self.device, workers=self.workers)

    def __call__(self, planned: Run, sub_seeds: Mapping[str, int], output: Path) -> dict[str, Any]:
        """Train the run; the ledger's ending.

        Raises:
            ValueError: As `paper`, and as the paper's run function.
        """
        return self.paper(planned)(planned, sub_seeds, output)


def search_run(
    settings: Mapping[str, Any], *, device: str | None = None, workers: int | None = None
) -> SearchRun:
    """The search's run function for `settings`, on `device` with `workers` (SearchRun's)."""
    return SearchRun(settings, device=device, workers=workers)


# The score


def run_score(values: Sequence[float | None], outcome: str | None, *, evaluations: int) -> float:
    """A run's score (module docstring): 0 if it diverged, else the mean of its last
    `evaluations` validation values, or of all of them if it has fewer; an undefined value
    counts as 0.

    Raises:
        ValueError: A run that didn't diverge and has no validation value.
    """
    if outcome == _DIVERGED:
        return 0.0
    if not values:
        raise ValueError("a run that didn't diverge has no validation evaluation to score")
    last = [value or 0.0 for value in values[-evaluations:]]
    return sum(last) / len(last)


def stage_values(
    points: Sequence[Mapping[str, Any]],
    stages: Sequence[Mapping[str, Any]],
    selects: Mapping[str, str],
) -> list[tuple[str, list[float | None]]]:
    """Each unit a run evaluated, in order, with its `select` aggregate's values at its
    own evaluations (module docstring): an evaluation belongs to the unit whose
    training problems, after the units before it, include its episodes count. `points` are the
    run's curve points, `stages` its units' outcomes, `selects` each unit's ROLE.NAME."""
    found = []
    start = 0
    for outcome in stages:
        end = start + outcome["trained"]
        role, _, name = selects[outcome["unit"]].partition(".")
        values = [
            point["aggregates"].get(name)
            for point in points
            if point["assessment"] == role
            and point["episodes"] is not None
            and start < point["episodes"] <= end
        ]
        if values:
            found.append((outcome["unit"], values))
        start = end
    return found


def staged_scores[K](
    runs: Mapping[K, tuple[str | None, Sequence[tuple[int, Sequence[float | None]]]]],
    *,
    evaluations: int,
) -> dict[K, float | None]:
    """One operation's runs scored on the furthest stage (module docstring):
    each is its outcome and its evaluated units, as (the unit's place in the protocol, its
    values), in order. 0 for a diverged one; the mean of the last `evaluations` values at the
    furthest stage (an undefined value as 0) for one that reached it; None for any other."""
    reached = {
        key: units[-1] for key, (outcome, units) in runs.items() if outcome != _DIVERGED and units
    }
    furthest = max((place for place, _ in reached.values()), default=None)
    scored: dict[K, float | None] = {}
    for key, (outcome, _) in runs.items():
        if outcome == _DIVERGED:
            scored[key] = 0.0
        elif key in reached and reached[key][0] == furthest:
            last = [value or 0.0 for value in reached[key][1][-evaluations:]]
            scored[key] = sum(last) / len(last)
        else:
            scored[key] = None
    return scored


def results(search: SearchSettings) -> list[dict[str, Any]]:
    """Every run of the three designs, in order (main, variations, edge_rates): its key,
    design, configuration, state, and, once it is done, its entry, outcome, wall-clock seconds,
    validation values and score.

    Raises:
        ValueError: A run with two done entries, naming them: the search runs each
            setting once, so one is to be invalidated before anything is scored.
    """
    role, _, aggregate = search.score.partition(".")
    ledger = Path(search.ledger)
    by_id = {entry["id"]: entry for entry in entries(ledger)} if ledger.is_dir() else {}
    found = []
    protocols = load_config(Path(_paper_settings()["protocols"])) if search.staged else {}
    for name in ("main", "variations", "edge_rates"):
        for planned in status(Path(search.designs[name]), [ledger])["each"]:
            row = {**planned, "design": name}
            done = [by_id[i] for i in planned["entries"] if _counted(by_id[i])]
            if len(done) > 1:
                raise ValueError(
                    f"the run {planned['configuration']} was done twice (entries "
                    f"{', '.join(entry['id'] for entry in done)}), and the search runs each "
                    "setting once: invalidate one (ssap_arithmetic.evidence.ledger.invalidate)"
                )
            if planned["state"] == "done" and done:
                entry = done[-1]
                store = Path(search.collected) / entry["id"]
                values = None
                staged = _name(search, planned["configuration"]) in search.staged
                if (store / "manifest.json").is_file():
                    collected = RecordStore(store)
                    points = collected.load_document("curves")["points"]
                    values = [
                        point["aggregates"].get(aggregate)
                        for point in points
                        if point["assessment"] == role
                    ]
                    if staged:  # each unit's own values, by its place
                        units = protocols[planned["configuration"]["protocol"]]["units"]
                        places = {unit["name"]: k for k, unit in enumerate(units)}
                        selects = {unit["name"]: unit["select"] for unit in units}
                        stages = collected.load_document("stages")["stages"]
                        row["units"] = [
                            (places[unit], own)
                            for unit, own in stage_values(points, stages, selects)
                        ]
                resources = entry["resources"] or {}
                row |= {
                    "entry": entry["id"],
                    "outcome": entry["outcome"],
                    "stage": entry["stage"],
                    "seconds": resources.get("wall_clock_seconds"),
                    "values": values,
                    "score": None
                    if values is None or staged  # a staged one's is its operation's (scores)
                    else run_score(values, entry["outcome"], evaluations=search.evaluations),
                }
            found.append(row)
    return found


def _counted(entry: Mapping[str, Any]) -> bool:
    return entry["status"] in ("completed", "phase_budget") and entry["invalidation"] is None


def _name(search: SearchSettings, configuration: Mapping[str, str]) -> str:
    """The searched configuration a design's configuration belongs to: the one whose
    identifying levels it holds.

    Raises:
        ValueError: None of them, or more than one.
    """
    rest = {k: v for k, v in configuration.items() if k not in (*_SEARCHED, "operation")}
    names = [name for name, levels in search.configurations.items() if levels == rest]
    if len(names) != 1:
        raise ValueError(f"{rest} is {len(names)} of the search's configurations, not one")
    return names[0]


def scores(
    search: SearchSettings,
    rows: Sequence[Mapping[str, Any]],
    name: str,
    rates: Sequence[str] | None = None,
) -> tuple[dict[Setting, float], dict[Setting, list[Mapping[str, Any]]]]:
    """The searched configuration `name`'s settings that are complete in `rows` (`results`),
    of `rates` only when given: each scored one's score, the mean of its runs' scores over the
    operations; and every complete one's runs, each with its score. A setting is complete when
    every one of its runs is done and collected. A staged configuration's runs are scored on
    each operation's furthest stage over these settings, and a setting with an unscored run
    has no score."""
    by_setting: dict[Setting, list[Mapping[str, Any]]] = {}
    for row in rows:
        if _name(search, row["configuration"]) == name:
            key = tuple(row["configuration"][factor] for factor in _SEARCHED)
            if rates is None or key[2] in rates:
                by_setting.setdefault(key, []).append(row)
    complete = {
        key: own for key, own in by_setting.items() if all(r.get("values") is not None for r in own)
    }
    if name in search.staged:
        complete = _staged(search, complete)
    return (
        {
            key: sum(r["score"] for r in own) / len(own)
            for key, own in complete.items()
            if all(r["score"] is not None for r in own)
        },
        complete,
    )


def _staged(
    search: SearchSettings, complete: Mapping[Setting, list[Mapping[str, Any]]]
) -> dict[Setting, list[Mapping[str, Any]]]:
    """The settings' runs, each with its score on its operation's furthest stage."""
    operations = {row["configuration"]["operation"] for own in complete.values() for row in own}
    scored: dict[tuple[Setting, str], float | None] = {}
    for operation in operations:
        runs = {
            key: (row["outcome"], row["units"])
            for key, own in complete.items()
            for row in own
            if row["configuration"]["operation"] == operation
        }
        given = staged_scores(runs, evaluations=search.evaluations)
        scored |= {(key, operation): value for key, value in given.items()}
    return {
        key: [{**row, "score": scored[key, row["configuration"]["operation"]]} for row in own]
        for key, own in complete.items()
    }


# The selection


def _rate(level: str) -> float:
    return float(level)


def _main_order(parameters: Mapping[tuple[str, str], int]) -> Callable[[Setting], Any]:
    return lambda s: (parameters[s[0], s[1]], _rate(s[2]))


def _exact(level: str) -> Fraction:
    return Fraction(Decimal(level))


def _nearest(main_rate: str) -> Callable[[str], Any]:
    """Orders rates by their distance from `main_rate` on a logarithmic scale, then lowest
    first. The distance is compared as the ratio of the larger to the smaller, exactly (as
    fractions of the levels' decimals), so two rates equally far, such as 3e-5 and 3e-3 from
    3e-4, tie exactly and never by rounding."""
    main = _exact(main_rate)

    def key(rate: str) -> tuple[Fraction, Fraction]:
        own = _exact(rate)
        return (max(own / main, main / own), own)

    return key


def _best[K](found: Mapping[K, float], order: Callable[[K], Any]) -> K:
    """The best-scoring key: the highest score's; a tie (to within rounding) to the first in
    `order`."""
    top = max(found.values())
    return min((key for key, value in found.items() if value >= top - _ROUNDING), key=order)


def _eligible[K](found: Mapping[K, float], delta: float) -> list[K]:
    """The keys within `delta` of the best score, exactly `delta` below included. Scores are
    means of accuracies held as floats, so the comparison allows for rounding (`_ROUNDING`):
    0.35 is within 0.05 of 0.40, though 0.4 - 0.05 is 0.35000000000000003 in floating point."""
    top = max(found.values())
    return [key for key, value in found.items() if value >= top - delta - _ROUNDING]


def edge_rate_for(rate: str, search: SearchSettings) -> str | None:
    """The rate run once more when the best-scoring rate is `rate`: `edge_rates`' rate for an
    end of the range, None for a rate inside it."""
    return search.edge_rates.get(rate)


def choose_main(
    found: Mapping[Setting, float], parameters: Mapping[tuple[str, str], int], delta: float
) -> Setting:
    """The main configuration's selected setting (module docstring): among those within `delta`
    of the best score, the fewest parameters, then the lowest rate."""
    return min(_eligible(found, delta), key=_main_order(parameters))


def choose_rate(found: Mapping[str, float], main_rate: str, delta: float) -> str:
    """A variation's selected rate (module docstring): among its rates within `delta` of its
    best score, the nearest `main_rate` on a logarithmic scale, then the lower."""
    return min(_eligible(found, delta), key=_nearest(main_rate))


def parameters(search: SearchSettings, run: Mapping[str, Any]) -> dict[tuple[str, str], int]:
    """The main configuration's parameter count at each width and number of blocks: its model,
    built on the CPU from the paper's run settings (`run`), the main configuration's condition
    and each size's levels, and its parameters counted."""
    from ssapling.models import registry

    from ssap_arithmetic.models.torch import register_components
    from ssap_arithmetic.study.sets.expand import expand, load_specification

    register_components()
    main = search.configurations[MAIN]
    plan = expand(load_specification(Path(run["specification"])))
    condition = plan.conditions[f"{main['view']} {main['utterances']}"]
    entry = run["model"]
    base = {
        **entry["settings"],
        **{key: condition[key] for key in entry["condition"] if key in condition},
        **run.get("levels", {}).get("latents", {}).get(main.get("latents", ""), {}),
        "device": "cpu",
    }
    counts = {}
    for width, widths in search.levels["width"].items():
        for blocks, depths in search.levels["blocks"].items():
            model: Any = registry.create(entry["name"], {**base, **widths, **depths})
            counts[width, blocks] = sum(p.numel() for _, p in model.named_parameters())
    return counts


# The steps


def _record(search: SearchSettings, name: str) -> Path:
    return Path(search.records) / f"{name}.json"


def _selected_main(search: SearchSettings) -> dict[str, str] | None:
    record = _record(search, MAIN)
    if not record.is_file():
        return None
    selected: dict[str, str] = json.loads(record.read_text(encoding="utf-8"))["selected"]
    return selected


def _progress(
    search: SearchSettings,
    rows: Sequence[Mapping[str, Any]],
    name: str,
    counts: Mapping[tuple[str, str], int] | None,
) -> dict[str, Any]:
    """Where the searched configuration `name` stands: its grid's settings, the keys still to
    run, and, once the grid is complete, its best, its edge rate, and, once that is complete
    too, its selection."""
    main_selected = _selected_main(search)
    if name != MAIN and main_selected is None:
        return {"name": name, "waiting": MAIN, "due": []}

    def own(row: Mapping[str, Any]) -> bool:
        return _name(search, row["configuration"]) == name

    def grid(row: Mapping[str, Any]) -> bool:
        return row["configuration"]["learning_rate"] in search.rates

    pending = [row for row in rows if own(row) and grid(row) and row["state"] != "done"]
    uncollected = [
        row for row in rows if own(row) and row["state"] == "done" and row.get("values") is None
    ]
    running = [row for row in rows if own(row) and row["state"] == "running"]
    state: dict[str, Any] = {
        "name": name,
        "due": [],
        "uncollected": uncollected,
        "running": running,
    }
    if pending:  # a run that is running isn't due: its launch holds it
        return {**state, "due": [row for row in pending if row["state"] != "running"]}
    in_grid, collected = scores(search, rows, name, search.rates)
    wanted = {
        tuple(row["configuration"][f] for f in _SEARCHED) for row in rows if own(row) and grid(row)
    }
    if set(collected) != wanted:
        return state  # done, but not all collected yet
    if name == MAIN:
        assert counts is not None
        order: Callable[[Setting], Any] = _main_order(counts)
    else:
        assert main_selected is not None
        nearest = _nearest(main_selected["learning_rate"])

        def order(s: Setting) -> Any:
            return nearest(s[2])

    if not in_grid:  # a staged configuration with no setting scored
        return {**state, "unscored": _reached(collected)}
    best = _best(in_grid, order)
    extra = edge_rate_for(best[2], search)
    state |= {"best": best, "edge_rates": extra}
    considered, complete = in_grid, collected
    if extra is not None:
        key = (best[0], best[1], extra)
        runs = [
            row
            for row in rows
            if own(row) and tuple(row["configuration"][f] for f in _SEARCHED) == key
        ]
        if any(row["state"] != "done" for row in runs):
            return {**state, "due": [r for r in runs if r["state"] not in ("done", "running")]}
        considered, complete = scores(search, rows, name, [*search.rates, extra])
        if key not in complete:
            return state  # done, but not collected yet
        if not considered:  # with the edge rate, no setting is scored
            return {"name": name, "due": [], "uncollected": [], "running": running,
                    "unscored": _reached(complete)}  # fmt: skip
    if name == MAIN:
        assert counts is not None
        selected = choose_main(considered, counts, search.delta)
    else:
        assert main_selected is not None
        rate = choose_rate(
            {key[2]: value for key, value in considered.items()},
            main_selected["learning_rate"],
            search.delta,
        )
        selected = (best[0], best[1], rate)
    eligible = _eligible(considered, search.delta)
    return {
        **state,
        "considered": considered,
        "complete": complete,
        "eligible": eligible,
        "selected": selected,
    }


def _reached(complete: Mapping[Setting, Sequence[Mapping[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Each rate's runs' stages, by operation: what an unscored configuration shows."""
    return {
        key[2]: {row["configuration"]["operation"]: row["stage"] for row in own}
        for key, own in complete.items()
    }


def plan(
    search: SearchSettings, counts: Mapping[tuple[str, str], int] | None = None
) -> dict[str, Any]:
    """What the search is to do next (module docstring): per configuration, its progress; the
    runs due, as `{launch file: [keys]}`, and each due key's configuration, operation,
    width, blocks and rate (`named`); and the configurations whose selection can be recorded
    now. `counts` are the main configuration's parameter counts (`parameters`), worked
    out here when they are needed and not given."""
    rows = results(search)
    names = list(search.configurations)
    progress = []
    for name in names:
        needs = name == MAIN and counts is None and _grid_done(search, rows)
        if needs:
            counts = parameters(search, _paper_settings())
        progress.append(_progress(search, rows, name, counts))
    due: dict[str, list[str]] = {}
    named: dict[str, str] = {}
    for state in progress:
        for row in state["due"]:
            due.setdefault(search.launch[row["design"]], []).append(row["key"])
            levels = row["configuration"]
            searched = " ".join(levels[factor] for factor in ("operation", *_SEARCHED))
            named[row["key"]] = f"{state['name']}: {searched}"
    ready = [
        state["name"]
        for state in progress
        if "selected" in state and not _record(search, state["name"]).is_file()
    ]
    return {"progress": progress, "due": due, "named": named, "ready": ready, "counts": counts}


def _grid_done(search: SearchSettings, rows: Sequence[Mapping[str, Any]]) -> bool:
    return all(
        row["state"] == "done"
        for row in rows
        if row["design"] == "main" and _name(search, row["configuration"]) == MAIN
    )


def _paper_settings() -> dict[str, Any]:
    return dict(load_config(RUN))


def select(
    search: SearchSettings, counts: Mapping[tuple[str, str], int] | None = None
) -> list[Path]:
    """Record each selection that is complete and not yet recorded (module docstring), the main
    configuration's first; the records written. A record is never rewritten."""
    written = []
    for name in search.configurations:
        made = plan(search, counts)
        counts = made["counts"]
        if name not in made["ready"]:
            continue
        state = next(s for s in made["progress"] if s["name"] == name)
        record = _record(search, name)
        record.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(_recorded(search, state, counts), indent=1) + "\n"
        with record.open("x", encoding="utf-8", newline="\n") as file:
            file.write(text)
        written.append(record)
    return written


def _levels(key: Setting) -> dict[str, str]:
    return dict(zip(_SEARCHED, key, strict=True))


def _recorded(
    search: SearchSettings, state: Mapping[str, Any], counts: Mapping[tuple[str, str], int] | None
) -> dict[str, Any]:
    """A selection record: what `select` writes for a configuration."""
    main = state["name"] == MAIN
    settings = []
    seconds = 0.0
    runs = 0
    for key, own in state["complete"].items():  # an unscored setting too
        entry = {**_levels(key), "score": state["considered"].get(key)}
        if main and counts is not None:
            entry["parameters"] = counts[key[0], key[1]]
        entry["executions"] = {  # the selection record's keys, as records/search/ holds them
            row["configuration"]["operation"]: {
                "entry": row["entry"],
                "outcome": row["outcome"],
                "stage": row["stage"],  # the unit it had reached: for D1, its curriculum stage
                "evaluations": len(row["values"]),
                "score": row["score"],
                "seconds": row["seconds"],
            }
            for row in own
        }
        seconds += sum(row["seconds"] or 0.0 for row in own)
        runs += len(own)
        settings.append(entry)
    record = {
        "configuration": state["name"],
        "rule": {
            "score": search.score,
            "evaluations": search.evaluations,
            "delta": search.delta,
            "rates": list(search.rates),
            **({"staged": True} if state["name"] in search.staged else {}),
        },
        "settings": settings,
        "best": _levels(state["best"]),
        "edge_rates": state["edge_rates"],
        "eligible": [_levels(key) for key in state["eligible"]],
        "selected": _levels(state["selected"]),
        "executions": runs,
        "gpu_hours": seconds / 3600,
    }
    if not main:
        selected_main = _selected_main(search)
        assert selected_main is not None
        record["main"] = selected_main
        for part in ("best", "selected"):
            record[part] = {**record[part], **{f: selected_main[f] for f in _SIZE}}
    return record


def differences(search: SearchSettings, run: Mapping[str, Any], design: Design) -> list[str]:
    """Where `run` (run.yaml's settings) and `design` (the baseline's, whose configuration
    files give each configuration's rate) differ from the selection records written so far, one
    line each, starting with the setting or the configuration's identifiers: the main
    configuration's width and blocks as the model's settings, and each recorded configuration's
    rate as its configuration file's. A configuration with no record yet isn't compared."""
    model = run["model"]["settings"]
    rates = {
        " ".join(group.factors[f][0] for f in CONFIGURATION_KEY if f in group.factors): rate
        for group in design.groups or []
        if (rate := group.learning_rate) is not None
    }
    found = []
    for name, levels in search.configurations.items():
        record = _record(search, name)
        if not record.is_file():
            continue
        selected = json.loads(record.read_text(encoding="utf-8"))["selected"]
        if name == MAIN:
            for factor in _SIZE:
                for setting, value in search.levels[factor][selected[factor]].items():
                    if model.get(setting) != value:
                        found.append(
                            f"{setting}: run.yaml has {model.get(setting)!r}; the search "
                            f"selected {value!r} ({factor} {selected[factor]})"
                        )
        key = " ".join(levels[factor] for factor in CONFIGURATION_KEY if factor in levels)
        rate = search.levels["learning_rate"][selected["learning_rate"]]["learning_rate"]
        if rates.get(key) != rate:
            found.append(
                f"{key}: the configuration file's learning rate is {rates.get(key)!r}; the "
                f"search selected {rate!r} for {name}"
            )
    return found


def table(search: SearchSettings) -> list[dict[str, Any]]:
    """The paper's table of configurations and their search, from the selection records: a row
    per recorded configuration (its runs, its selected setting, its GPU-hours), then the total."""
    rows = []
    for name in search.configurations:
        record = _record(search, name)
        if record.is_file():
            held = json.loads(record.read_text(encoding="utf-8"))
            rows.append(
                {
                    "configuration": name,
                    "runs": held["executions"],  # the selection record's key
                    "selected": held["selected"],
                    "gpu_hours": held["gpu_hours"],
                }
            )
    total = {
        "configuration": "total",
        "runs": sum(row["runs"] for row in rows),
        "selected": None,
        "gpu_hours": sum(row["gpu_hours"] for row in rows),
    }
    return [*rows, total]
