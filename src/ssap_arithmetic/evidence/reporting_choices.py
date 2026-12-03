"""The checks on reporting choices.

The paper's table of checks on reporting choices re-analyses the same agents under seven
choices, with no further training: one accuracy statement per configuration and operation
(the main configuration's alone for the choices read from stored parameters). Each statement is
classed against the SSAP mean: `unchanged` when it lies within δ of it, `narrowed` otherwise
(the paper's "differs"), and `unresolved` when there is nothing to compute it from.

Conclusions use longer-length accuracy, or in-range accuracy where longer-length accuracy is at
floor (the statement's `reported` collection).

Each choice's statement:

- **one run in place of all: the first run**: run 1's accuracy.
- **one run in place of all: the best of the first n runs**: the highest accuracy of runs 1 to n
  on that collection.
- **checkpoint selection: selected on the test set** (the main configuration): the mean, over
  runs, of the highest accuracy among each one's stored parameters.
- **step limit: doubled**: the mean accuracy with the double limit's results in place.
- **stricter stopping rule** (the main configuration): the mean accuracy of the parameters
  each stricter rule would have kept, with what training had cost when the rule ended it.

The two checks on stored sets (checkpoint selection, the stopping rules) are `unresolved` while
one of the configuration's runs has no stored sets, naming it: `report` passes on only complete
sets, so a run partly tested counts as having none.

**Replaying a stopping rule** (`replay`). A stored set exists for every validation, with the
validation accuracy the rule read. The declared rule (the paper's stopping rule) keeps the best
accuracy so far (a strictly higher one replaces it) and ends at mastery, or once the best is
above zero and no higher accuracy has followed for the patience, counted from the later of the
best and the warm-up's end. A stricter rule changes the warm-up or the patience, and is
replayed over the same evaluations: where it fires before the run's own end it selects a
stored set (the best so far; at mastery, the evaluation itself), and its cost is the one at the
evaluation where it fires, since the paper's totals include the training discarded at a
restore. Where it doesn't, the run ended as declared, and its own final results stand. The
third rule stops at a number of problems, or at the run's end if earlier, with the last
parameters kept: the stored set at that evaluation, or the last one.
"""

import statistics
from collections.abc import Mapping, Sequence
from typing import Any

from .measures import equal_weight, merged
from .rules import MAIN, Rules, Stopping, StoppingRule

__all__ = ["accuracy_effect", "choice_conclusions", "replay", "tally"]

EFFECTS = ("unchanged", "narrowed", "reversed", "tied", "unresolved")


def accuracy_effect(value: float | None, ssap: float | None, delta: float) -> str:
    """An accuracy statement's effect (module docstring)."""
    if value is None or ssap is None:
        return "unresolved"
    if abs(value - ssap) > delta + 1e-12:
        return "narrowed"
    return "unchanged"


def replay(
    sets: Sequence[Mapping[str, Any]], declared: Stopping, rule: StoppingRule
) -> Mapping[str, Any] | None:
    """The stored set a stricter stopping rule would have kept, of a run's `sets` in order of
    their episodes (module docstring); None when the rule doesn't fire before the run's own end,
    so its declared ending stands."""
    found = _replayed(sets, declared, rule)
    return None if found is None else found[0]


def _replayed(
    sets: Sequence[Mapping[str, Any]], declared: Stopping, rule: StoppingRule
) -> tuple[Mapping[str, Any], Mapping[str, Any]] | None:
    """`replay`'s set, and the set of the evaluation at which the rule ends training, whose
    costs are the rule's; None as `replay`."""
    if not sets:
        return None
    if rule.stop is not None:
        reached = [held for held in sets if held["episodes"] >= rule.stop]
        kept = reached[0] if reached else sets[-1]
        return kept, kept
    warm_up = declared.warm_up if rule.warm_up is None else rule.warm_up
    patience = declared.patience if rule.patience is None else rule.patience
    best: Mapping[str, Any] | None = None
    for position, held in enumerate(sets):
        value = held["value"] or 0.0
        if value > (best["value"] if best is not None else 0.0):
            best = held
        last = position == len(sets) - 1
        if value >= declared.mastery:
            return None if last else (held, held)
        waited = held["episodes"] - max(best["episodes"], warm_up) if best is not None else 0
        if best is not None and waited >= patience:
            return None if last else (best, held)
    return None


def _mean(values: Sequence[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _accuracies(found: Sequence[Mapping[str, Any]], collection: str) -> dict[int, float]:
    """Each run's accuracy on `collection`, by run number."""
    return {
        e["run"]: e["collections"][collection]["accuracy"]
        for e in found
        if collection in e["collections"] and e["collections"][collection]["accuracy"] is not None
    }


def choice_conclusions(
    analysed: Mapping[tuple[str, str], Mapping[str, Any]],
    tables: Mapping[str, Any],
    stored: Mapping[str, Any],
    rules: Rules,
) -> list[dict[str, Any]]:
    """Every reporting choice's conclusions, each classed against the SSAP mean (module
    docstring).

    `analysed` holds, by (configuration, level): its per-run records `rows`, its runs' measures
    `found`, its interpretation `interpretations` and its `statement`."""
    made: list[dict[str, Any]] = []
    delta = rules.delta

    def conclude(choice: str, kind: str, name: str, level: str, collection: str | None,
                 value: Any, ssap: Any, effect: str, why: str | None = None) -> None:  # fmt: skip
        made.append({"choice": choice, "kind": kind, "configuration": name, "level": level,
                     "collection": collection, "value": value, "ssap": ssap, "effect": effect,
                     "why": why})  # fmt: skip

    def longer(name: str, level: str, collection: str) -> float | None:
        """The configuration's mean accuracy with the longer limit's results in place."""
        values = []
        for row in analysed[name, level]["rows"]:
            own = tables.get(row["id"], {})
            if collection in own:
                table = merged(
                    own[collection], own.get(f"{rules.reporting_choices.double_limit}-{collection}")
                )
                value = equal_weight(table, group=rules.group)
                if value is not None:
                    values.append(value)
        return _mean(values)

    def statements(choice: str, value_of: Any) -> None:
        """One accuracy statement per configuration and level: `value_of(name, level,
        collection)` gives the choice's accuracy (or None, with nothing to compute it from)."""
        for (name, level), held in analysed.items():
            collection = held["statement"]["reported"]
            ssap = held["statement"]["accuracy"][collection]["mean"]
            value = value_of(name, level, collection)
            effect = accuracy_effect(value, ssap, delta)
            conclude(choice, "accuracy", name, level, collection, value, ssap, effect)

    # One run in place of all
    def first(name: str, level: str, collection: str) -> float | None:
        return _accuracies(analysed[name, level]["found"], collection).get(1)

    def best(name: str, level: str, collection: str) -> float | None:
        held = _accuracies(analysed[name, level]["found"], collection)
        among = [value for run, value in held.items() if run <= rules.reporting_choices.runs]
        return max(among) if among else None

    few = rules.reporting_choices.runs
    for choice, value_of in (("one run in place of all: the first run", first),
                             (f"one run in place of all: the best of the first {few} runs",
                              best)):  # fmt: skip
        statements(choice, value_of)

    # Checkpoint selection on the test set (the main configuration)
    def selected(name: str, level: str, collection: str) -> float | None:
        highest = []
        for row in analysed[name, level]["rows"]:
            values = [
                held["results"][collection][rules.reporting_choices.aggregate]["value"]
                for held in stored.get(row["id"], [])
                if collection in held["results"]
            ]
            values = [value for value in values if value is not None]
            if values:
                highest.append(max(values))
        return _mean(highest)

    def lacking(name: str, level: str) -> str | None:
        """Why a check on stored sets is unresolved: a run without them, or None."""
        runs = [row["run"] for row in analysed[name, level]["rows"] if not stored.get(row["id"])]
        return f"runs without complete stored sets: {', '.join(map(str, runs))}" if runs else None

    for (name, level), held in analysed.items():
        if name == MAIN:
            collection = held["statement"]["reported"]
            ssap = held["statement"]["accuracy"][collection]["mean"]
            missing = lacking(name, level)
            value = None if missing else selected(name, level, collection)
            conclude("checkpoint selection: selected on the test set", "accuracy", name, level,
                     collection, value, ssap, accuracy_effect(value, ssap, delta),
                     missing)  # fmt: skip

    # Step limit: doubled
    statements("step limit: doubled", longer)

    # Stricter stopping rule (the main configuration)
    stopping = rules.reporting_choices.stopping
    for rule_name, rule in stopping.rules.items():
        for (name, level), held in analysed.items():
            if name != MAIN:
                continue
            collection = held["statement"]["reported"]
            ssap = held["statement"]["accuracy"][collection]["mean"]
            choice = f"stricter stopping rule: {rule_name}"
            missing = lacking(name, level)
            if missing:
                conclude(choice, "accuracy", name, level, collection, None, ssap,
                         "unresolved", missing)  # fmt: skip
                continue
            values, costs = [], []
            for row, e in zip(held["rows"], held["found"], strict=True):
                sets = stored[row["id"]]
                found = _replayed(sets, stopping, rule)
                if found is None:  # the declared ending stands: the run's own results
                    own = e["collections"].get(collection, {}).get("accuracy")
                    cost = sets[-1]["costs"]["total"].get(stopping.cost)
                else:  # the kept set's accuracy, at the cost when the rule ends training
                    kept, ended = found
                    own = (
                        kept["results"]
                        .get(collection, {})
                        .get(rules.reporting_choices.aggregate, {})
                        .get("value")
                    )
                    cost = ended["costs"]["total"].get(stopping.cost)
                if own is not None:
                    values.append(own)
                    costs.append(cost)
            value = _mean(values)
            known = [cost for cost in costs if cost is not None]
            conclude(choice, "accuracy", name, level, collection, value, ssap,
                     accuracy_effect(value, ssap, delta),
                     None if not known else f"mean cost {statistics.fmean(known):.0f}")  # fmt: skip
    return made


def tally(conclusions: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The paper's table of checks on reporting choices: per choice, in the order
    first met, how many of its conclusions have each effect, by kind, and the first example of
    each effect."""
    rows: dict[str, dict[str, Any]] = {}
    for conclusion in conclusions:
        row = rows.setdefault(
            conclusion["choice"],
            {"choice": conclusion["choice"], "by_kind": {}, "examples": {}},
        )
        effect = conclusion["effect"]
        kind = row["by_kind"].setdefault(conclusion["kind"], dict.fromkeys(EFFECTS, 0))
        kind[effect] += 1
        row["examples"].setdefault(
            effect,
            {key: conclusion[key] for key in ("kind", "configuration", "level", "collection",
                                              "value", "ssap", "why")},
        )  # fmt: skip
    return list(rows.values())
