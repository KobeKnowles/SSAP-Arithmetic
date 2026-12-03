"""The paper's analysis rules: the rules that decide what the paper claims.

Everything is a pure function of the files the `records` command wrote (the per-run records, the
problems file) and of a rules file, so each number in the paper's tables can be worked by hand:

    rules = load_rules("configs/baseline/rules.yaml")
    rows = counted_runs(per_run, rules, "main", "division")
    found = [measured(row, tables, rules) for row in rows]
    interpretations(found, rules)      # the interpretation rows, decided by the δ rule
    statement(found, rows, rules)      # the configuration's accuracy, runs reaching, scope
    comparison(entries, rules, "D1")   # a variation against the main configuration

**The δ rule**: a measure holds against its reference when the lower end of the 95 % interval
of their difference lies above -δ. For a configuration the interval is the t-interval over its
runs' differences, each run's measure less its own reference. With fewer than two runs there is
no interval, and the rule stays unresolved, which is never support. A lower end exactly at -δ
is not above it, whatever the last bit of its floating-point value says (0.90 - 0.95 is
-0.04999999999999993).

**The four interpretations** (the paper's table of interpretations), for one configuration on
one operation:

- `unseen`: accuracy on the formation range's collection, against the `reaching` threshold;
- `larger`: accuracy at each L of the collection beyond the range, against the same run's
  accuracy on the formation range; one row per L;
- `structures`: a family's accuracy, against uniform-sample accuracy at the family's length
  pairs; one row per collection and family;
- `procedure`: teacher agreement on correct problems, against full agreement, 1; one row per
  collection.

`larger` holds up to a **scope**: the last L of the unbroken run of lengths that hold, from the
first beyond the formation range; when the first fails, the scope is the formation range's own
largest L. `procedure` and a configuration's mean efficiency take only runs with at least
`at_least` correct problems on the collection, and say how many qualify.

**A comparison** of a variation with the main configuration is read from the data of the forest
the rules name (`comparisons`; `evidence.figures`, a forest over seed pairs), so the tables and
the figure can't disagree: its primary difference, main less variation, with its t-interval over
pairs; whether its predicted effect holds (equal or higher accuracy: the lower end above -δ;
higher accuracy: the interval above zero); and the cost ratio, main over variation.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ssapling.core import load_config, setting, validate_settings

from ssap_arithmetic.evaluate.uncertainty import log_ratios, paired, runs

from .measures import at_lengths, by_pair, equal_weight, families, over_correct

__all__ = [
    "Grouped",
    "Part",
    "Rules",
    "Share",
    "check_rules",
    "comparison",
    "counted_runs",
    "decide",
    "interpretations",
    "load_rules",
    "measured",
    "passes",
    "reaching",
    "scope",
    "statement",
    "summary",
]

MAIN = "main"
_ROUNDING = 1e-9  # far below any real difference, far above float error


# The settings


@dataclass(frozen=True)
class Variation:
    """A variation: the one level in which it differs from the main configuration."""

    factor: str = setting(min_length=1, description="The factor it changes.")
    level: str = setting(min_length=1, description="Its level of that factor.")
    predicted: Literal["equal_or_higher", "higher"] = setting(
        description="The main configuration's predicted primary effect against it."
    )


@dataclass(frozen=True)
class Collections:
    """The tables of the problems file the rules read."""

    range: str = setting(min_length=1, description="The formation range's collection.")
    beyond: str = setting(min_length=1, description="The collection of larger problems.")
    holdout: str | None = setting(None, description="The first holdout's table, once there.")


@dataclass(frozen=True)
class StoppingRule:
    """A stricter stopping rule: what it changes of the declared one."""

    warm_up: int | None = setting(None, ge=0, description="Its warm-up, in training problems.")
    patience: int | None = setting(None, ge=1, description="Its patience, in training problems.")
    stop: int | None = setting(
        None, ge=1, description="Stop at this many problems, keeping the last parameters."
    )


@dataclass(frozen=True)
class Stopping:
    """The declared stopping rule's numbers, and the stricter rules replayed against it."""

    warm_up: int = setting(ge=0, description="The declared warm-up, in training problems.")
    patience: int = setting(ge=1, description="The declared patience, in training problems.")
    mastery: float = setting(description="The validation accuracy that ends a stage.")
    rules: dict[str, StoppingRule] = setting(description="The stricter rules, by name.")
    cost: str = setting(
        "trained_steps", description="The cost stream reported with each rule's accuracy."
    )


@dataclass(frozen=True)
class ReportingChoices:
    """The checks on reporting choices' settings."""

    runs: int = setting(ge=1, description="The best of runs 1 to this many.")
    double_limit: str = setting(
        min_length=1, description="The double-limit tables' prefix: double-limit-<final>."
    )
    stopping: Stopping = setting(description="The stricter stopping rules.")
    aggregate: str = setting(
        "exact_equal", description="The aggregate read of a stored parameter set's results."
    )


@dataclass(frozen=True)
class Diagnostic:
    """A variation's accuracy at the main configuration's step limit."""

    variation: str = setting(min_length=1, description="The variation, by name.")
    step_limit: float = setting(gt=0, description="The step limit, in the teacher's steps.")
    covered: float = setting(gt=0, description="The longer record's limit, in the teacher's steps.")


@dataclass(frozen=True)
class Grouped:
    """A collection's accuracy grouped by one entry of the length pair."""

    collection: str = setting(min_length=1, description="The collection: a problems table.")
    entry: int = setting(ge=0, le=1, description="The entry of the length pair: 0 or 1.")
    levels: list[str] = setting(
        min_length=1, description="The levels of `by` it is given on (others have no such group)."
    )


@dataclass(frozen=True)
class Part:
    """Steps and their workspace part: two per-run records fields, or two measures of a forest
    row."""

    steps: str = setting(min_length=1, description="Every step.")
    workspace: str = setting(min_length=1, description="The steps that are workspace actions.")


@dataclass(frozen=True)
class Share:
    """The main configuration's steps that aren't workspace actions, as a share of its steps, in
    a variation's comparison."""

    variation: str = setting(min_length=1, description="The variation, by name.")
    training: Part = setting(
        description="Two per-run records fields: training's steps and its workspace part."
    )
    testing: Part = setting(
        description="Two measures of the variation's forest row, over the problems both solve."
    )


@dataclass(frozen=True)
class Rules:
    """A paper's rules file (module docstring)."""

    reaching: float = setting(
        description="The accuracy a run reaches to count among the runs reaching it."
    )
    delta: float = setting(gt=0, description="δ: the margin of every decision rule.")
    at_least: int = setting(
        ge=1, description="Correct problems for a run to enter a mean over correct ones."
    )
    main: dict[str, str] = setting(description="The main configuration's level of each factor.")
    by: str = setting(min_length=1, description="The factor each claim is made per.")
    variations: dict[str, Variation] = setting(description="The variations, by name, in order.")
    collections: Collections = setting(description="The tables read.")
    accuracy: dict[str, str] = setting(
        description="Each collection's accuracy field of the per-run records."
    )
    costs: dict[str, str] = setting(description="The cost fields of the per-run records, by name.")
    comparisons: str = setting(
        min_length=1, description="The figure the comparisons are read from."
    )
    cost: str = setting(
        min_length=1, description="That figure's panel of the cost ratio a comparison reports."
    )
    reporting_choices: ReportingChoices = setting(description="The checks on reporting choices.")
    group: str = setting("uniform", description="The group of the uniform-sample problems.")
    shortest: str | None = setting(None, description="The shortest problems' accuracy field.")
    seconds: str | None = setting(None, description="The wall-clock seconds' field.")
    device: str | None = setting(None, description="The device's field.")
    diagnostic: Diagnostic | None = setting(None, description="The step limit diagnostic, or none.")
    grouped: dict[str, Grouped] = setting(
        default_factory=dict,
        description="Accuracies grouped by an entry of the length pair, by name.",
    )
    share: Share | None = setting(
        None, description="A variation's share of main steps it lacks, or none."
    )
    search: str | None = setting(None, description="The search's selection records' folder.")

    def validate(self) -> None:
        problems = []
        if self.by in self.main:
            problems.append(f"main gives a level of {self.by!r}, the factor claims are made per")
        for name, variation in self.variations.items():
            if self.main.get(variation.factor) == variation.level:
                problems.append(f"variations.{name} is the main configuration's own level")
            if variation.factor not in self.main:
                problems.append(f"variations.{name}: main gives no level of {variation.factor!r}")
        named = self.diagnostic.variation if self.diagnostic is not None else None
        if named is not None and named not in self.variations:
            problems.append(f"diagnostic.variation: {named!r} isn't one of the variations")
        named = self.share.variation if self.share is not None else None
        if named is not None and named not in self.variations:
            problems.append(f"share.variation: {named!r} isn't one of the variations")
        tables = {self.collections.range, self.collections.beyond, self.collections.holdout}
        for name, grouped in self.grouped.items():
            if grouped.collection not in tables:
                problems.append(
                    f"grouped.{name}: {grouped.collection!r} isn't one of the collections"
                )
        for collection in (self.collections.range, self.collections.beyond):
            if collection not in self.accuracy:
                problems.append(f"accuracy gives no field for {collection!r}")
        if problems:
            raise ValueError("; ".join(problems))

    def levels(self, name: str) -> dict[str, str]:
        """The configuration `name`'s level of each factor: main, or a variation's."""
        if name == MAIN:
            return dict(self.main)
        variation = self.variations[name]
        return {**self.main, variation.factor: variation.level}

    def names(self) -> list[str]:
        """The configurations, the main one first."""
        return [MAIN, *self.variations]


def load_rules(path: str | Path) -> Rules:
    """The rules file at `path`.

    Raises:
        ConfigError: The file is malformed, naming every problem.
    """
    return validate_settings(Rules, load_config(Path(path)))


def check_rules(
    rules: Rules,
    figures: Any,
    per_run: Mapping[str, Any],
    factors: Mapping[str, Sequence[str]],
) -> None:
    """Refuse rules the figures file, the per-run records and the design (`factors`) can't
    serve, naming each problem: a `comparisons` figure that isn't one of the file's forests, or
    whose rows aren't the variations; a `cost` that isn't one of its panels; a share's measure
    its variation's row lacks; a field the per-run records don't have; a grouping's level that
    isn't one of the design's levels of `by`.

    Raises:
        ValueError: Any of these.
    """
    problems = []
    figure = None if figures is None else figures.figures.get(rules.comparisons)
    if figure is None or getattr(figure, "kind", None) != "forest":
        problems.append(f"comparisons: {rules.comparisons!r} isn't a forest of the figures file")
    else:
        if list(figure.rows) != list(rules.variations):
            problems.append(
                f"comparisons: {rules.comparisons!r} has the rows {', '.join(figure.rows)}, "
                f"and the variations are {', '.join(rules.variations)}"
            )
        if rules.cost not in figure.panels:
            problems.append(f"cost: {rules.cost!r} isn't a panel of {rules.comparisons!r}")
        if rules.share is not None:
            extra = figure.extra.get(rules.share.variation, {})
            measures = {*figure.panels, *(name for named in extra.values() for name in named)}
            testing = rules.share.testing
            problems += [
                f"share: {name!r} isn't a measure of the row {rules.share.variation!r}"
                for name in (testing.steps, testing.workspace)
                if name not in measures
            ]
    fields = [*rules.accuracy.values(), *rules.costs.values()]
    fields += [f for f in (rules.shortest, rules.seconds, rules.device) if f is not None]
    if rules.share is not None:
        fields += [rules.share.training.steps, rules.share.training.workspace]
    problems += [
        f"the per-run records have no field {field!r}"
        for field in fields
        if field not in per_run["columns"]
    ]
    levels = factors.get(rules.by, ())
    problems += [
        f"grouped.{name}: {level!r} isn't a level of {rules.by!r} ({', '.join(levels)})"
        for name, grouped in rules.grouped.items()
        for level in grouped.levels
        if level not in levels
    ]
    if problems:
        raise ValueError("the rules can't be applied: " + "; ".join(problems))


# Runs and their measures


def counted_runs(
    per_run: Mapping[str, Any], rules: Rules, name: str, level: str
) -> list[Mapping[str, Any]]:
    """The configuration's counted runs on `level` of the rules' `by` factor, by run."""
    wanted = {**rules.levels(name), rules.by: level}
    found = [
        row
        for row in per_run["rows"]
        if row["counted"] and all(row["configuration"].get(f) == v for f, v in wanted.items())
    ]
    return sorted(found, key=lambda row: row["run"])


def measured(row: Mapping[str, Any], tables: Mapping[str, Any], rules: Rules) -> dict[str, Any]:
    """One run's measures from its tables: for each collection it has, its primary accuracy,
    accuracy by length pair and at each L, each family against its reference, and teacher
    agreement and efficiency over its correct uniform-sample problems with their number."""
    own = tables.get(row["id"], {})
    names = [rules.collections.range, rules.collections.beyond, rules.collections.holdout]
    found: dict[str, Any] = {"id": row["id"], "run": row["run"], "collections": {}}
    for name in names:
        if name is None or name not in own:
            continue
        table = own[name]
        agreement, correct = over_correct(table, "agreement_if_correct", group=rules.group)
        efficiency, _ = over_correct(table, "efficiency_if_correct", group=rules.group)
        found["collections"][name] = {
            "accuracy": equal_weight(table, group=rules.group),
            "pairs": by_pair(table, group=rules.group),
            "at": at_lengths(table, group=rules.group),
            "families": families(table, uniform=rules.group),
            "agreement": agreement,
            "efficiency": efficiency,
            "correct": correct,
        }
    return found


# The δ rule


def summary(values: Sequence[float], bounds: tuple[float, float] | None = None) -> dict[str, Any]:
    """A configuration's summary of one measure: n, mean, SD, range, and the t-interval for the
    mean, cut to `bounds`. With one value the SD and the interval are None; with none,
    everything is."""
    if not values:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None, "low": None,
                "high": None}  # fmt: skip
    found = runs(list(values))
    low, high = found.interval.low, found.interval.high
    if bounds is not None and low is not None and high is not None:
        low, high = max(low, bounds[0]), min(high, bounds[1])
    return {"n": len(values), "mean": found.mean, "sd": found.sd, "min": found.range[0],
            "max": found.range[1], "low": low, "high": high}  # fmt: skip


def passes(low: float | None, delta: float) -> bool | None:
    """The δ rule's last step: whether an interval's lower end `low` lies above -δ (at -δ
    itself it doesn't, whatever the float's last bit says); None, unresolved, with no interval."""
    return None if low is None else bool(low > -delta + _ROUNDING)


def decide(differences: Sequence[float], delta: float) -> dict[str, Any]:
    """The δ rule over a configuration's runs: the mean of `differences` (each run's measure
    less its reference) with its t-interval, and whether the measure holds: the lower end above
    -δ. None with fewer than two differences: unresolved."""
    if not differences:
        return {"n": 0, "estimate": None, "low": None, "high": None, "holds": None}
    interval = paired(list(differences))
    return {"n": interval.n, "estimate": interval.estimate, "low": interval.low,
            "high": interval.high, "holds": passes(interval.low, delta)}  # fmt: skip


def interpretations(found: Sequence[Mapping[str, Any]], rules: Rules) -> list[dict[str, Any]]:
    """The interpretation rows for one configuration on one operation, each decided by the δ
    rule over its runs' measures `found` (module docstring):
    {row, collection, split, measure, reference, n, estimate, low, high, holds}, `measure` and
    `reference` the means over the runs used."""
    inner, beyond = rules.collections.range, rules.collections.beyond
    rows: list[dict[str, Any]] = []

    def row(
        name: str,
        collection: str,
        split: Any,
        pairs: Sequence[tuple[float, float]],
        **extra: Any,
    ) -> None:
        decided = decide([measure - reference for measure, reference in pairs], rules.delta)
        rows.append(
            {
                "row": name,
                "collection": collection,
                "split": split,
                "measure": _mean([measure for measure, _ in pairs]),
                "reference": _mean([reference for _, reference in pairs]),
                **decided,
                **extra,
            }
        )

    has = [e["collections"] for e in found]
    ranged = [c[inner] for c in has if inner in c and c[inner]["accuracy"] is not None]
    row("unseen", inner, None, [(c["accuracy"], rules.reaching) for c in ranged])
    both = [c for c in has if inner in c and beyond in c and c[inner]["accuracy"] is not None]
    for length in sorted({length for c in both for length in c[beyond]["at"]}):
        pairs = [(c[beyond]["at"][length], c[inner]["accuracy"]) for c in both
                 if length in c[beyond]["at"]]  # fmt: skip
        row("larger", beyond, length, pairs)
    for collection in (inner, beyond):
        held = [c[collection] for c in has if collection in c]
        names = list(dict.fromkeys(family for c in held for family in c["families"]))
        for family in names:
            own = [c["families"][family] for c in held if family in c["families"]]
            # a run left with nothing to compare is left out, and the pairs any run dropped
            # (no complement there) are listed
            pairs = [(f["accuracy"], f["reference"]) for f in own if f["accuracy"] is not None]
            dropped = sorted({tuple(pair) for f in own for pair in f["dropped"]})
            row("structures", collection, family, pairs, dropped=dropped)
    for collection in (inner, beyond):
        qualify = [c[collection] for c in has
                   if collection in c and c[collection]["correct"] >= rules.at_least
                   and c[collection]["agreement"] is not None]  # fmt: skip
        row("procedure", collection, None, [(c["agreement"], 1.0) for c in qualify])
    return rows


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def scope(rows: Sequence[Mapping[str, Any]], formation: int) -> int:
    """The largest L the `larger` interpretation holds up to: the last of the
    unbroken run of lengths that hold, from the first; `formation`, the formation range's own
    largest L, when the first doesn't hold or there is none."""
    reached = formation
    for outcome in sorted((r for r in rows if r["row"] == "larger"), key=lambda r: r["split"]):
        if outcome["holds"] is not True:
            break
        reached = outcome["split"]
    return reached


def reaching(values: Sequence[float], threshold: float) -> dict[str, Any]:
    """A configuration's runs reaching `threshold` on one collection, from its runs' accuracies
    `values`: the runs at or above it, and their fraction."""
    if not values:
        return {"count": 0, "n": 0, "fraction": None}
    count = sum(value >= threshold for value in values)
    return {"count": count, "n": len(values), "fraction": count / len(values)}


def statement(
    found: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]], rules: Rules
) -> dict[str, Any]:
    """A configuration's accuracy statement on one operation: each collection's summary over
    its runs (the interval cut to 0 and 1) and its runs reaching the threshold (`reaching`);
    the holdout collection's too, once a run has its table, which nothing else here reads; the
    collection its conclusions are `reported` on (beyond the range, or the range when the mean
    beyond it lies below δ: at floor); and its `larger` scope."""
    inner, beyond, outer = (rules.collections.range, rules.collections.beyond,
                            rules.collections.holdout)  # fmt: skip
    collections = [inner, beyond]
    if outer is not None and any(outer in e["collections"] for e in found):
        collections.append(outer)
    accuracy, reached = {}, {}
    for collection in collections:
        values = [e["collections"][collection]["accuracy"] for e in found
                  if collection in e["collections"]
                  and e["collections"][collection]["accuracy"] is not None]  # fmt: skip
        accuracy[collection] = summary(values, (0.0, 1.0))
        reached[collection] = reaching(values, rules.reaching)
    mean = accuracy[beyond]["mean"]
    floor = mean is not None and mean < rules.delta
    lengths = [length for e in found if inner in e["collections"]
               for length in e["collections"][inner]["at"]]  # fmt: skip
    formation = max(lengths) if lengths else 0
    return {
        "n": len(found),
        "accuracy": accuracy,
        "reaching": reached,
        "reported": inner if floor else beyond,
        "formation": formation,
        "scope": scope(rows, formation),
    }


# Comparisons


def _entry(entries: Sequence[Mapping[str, Any]], row: str, marker: str) -> list[Mapping[str, Any]]:
    return [e for e in entries if e["row"] == row and e["marker"] == marker]


def comparison(
    entries: Sequence[Mapping[str, Any]],
    rules: Rules,
    name: str,
    level: str,
    operations: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """The variation `name` against the main configuration on `level`, read from the forest's
    entries: the primary panel and its difference, main less variation, with its interval;
    `direction`, the side the interval excludes zero on ("main", "variation", or None when it
    includes zero or there is no interval); whether the predicted effect holds (None:
    unresolved, fewer than two pairs); and the cost ratio, main over variation, the rules'
    `cost` panel's. Given `operations` (main's and the variation's operations per step), the
    ratio of floating-point operations, main over variation, each pair's processed steps times
    its configuration's operations per step, with the log-ratio t-interval over the pairs (None
    without them)."""
    own = _entry(entries, name, level)
    primary = next((e for e in own if e["primary"]), None)
    cost = next((e for e in own if e["panel"] == e["measure"] == rules.cost), None)
    difference = {key: (primary[key] if primary else None) for key in ("estimate", "low", "high")}
    difference["n"] = primary["n"] if primary else 0
    low, high = difference["low"], difference["high"]
    direction = None
    if low is not None and high is not None:
        direction = "main" if low > 0 else ("variation" if high < 0 else None)
    predicted = rules.variations[name].predicted
    holds = None
    if low is not None:
        equal = low > -rules.delta + _ROUNDING
        holds = bool(equal) if predicted == "equal_or_higher" else bool(low > 0)
    ratio = None
    if operations is not None and cost is not None and cost["pairs"]:
        main_ops, variation_ops = operations
        found = log_ratios(
            [(pair["first"] * main_ops, pair["second"] * variation_ops) for pair in cost["pairs"]]
        )
        ratio = {"estimate": found.estimate, "low": found.low, "high": found.high, "n": found.n}
    return {
        "variation": name,
        "level": level,
        "primary": primary["panel"] if primary else None,
        "operations": ratio,
        "difference": difference,
        "direction": direction,
        "predicted": predicted,
        "holds": holds,
        "cost": None
        if cost is None
        else {key: cost[key] for key in ("estimate", "low", "high", "n")},
    }


def by_length(found: Sequence[Mapping[str, Any]], rules: Rules) -> dict[str, dict[int, Any]]:
    """A configuration's accuracy at each L of every collection: the summary over its runs of
    each one's accuracy at L."""
    made: dict[str, dict[int, Any]] = {}
    named = (rules.collections.range, rules.collections.beyond, rules.collections.holdout)
    for collection in named:
        held = [e["collections"][collection]["at"] for e in found if collection in e["collections"]]
        if collection is None or not held:
            continue
        lengths = sorted({length for at in held for length in at})
        made[collection] = {
            length: summary([at[length] for at in held if length in at], (0.0, 1.0))
            for length in lengths
        }
    return made
