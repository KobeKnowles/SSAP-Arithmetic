"""One run's measures, from its per-problem tables: the numbers the paper's rules decide on.

A per-problem table is what `collect` keeps of a final: each problem's id, descriptors and
measurements, by column. Every function here is a pure function of one table
(or two), so the analysis can be worked by hand from the problems file.

    table = {"final": "longer-length", "ids": [...],
             "descriptors": {"lengths": [[6, 1], ...], "group": [...], "family": [...]},
             "measurements": {"exact": [...], "steps": [...], "t_teach": [...], ...}}

- `by_pair(table)`: accuracy at each length pair, over the uniform-sample problems there.
- `equal_weight(table)`: the paper's primary accuracy, the mean of `by_pair` over the pairs, each
  pair weighing the same ("accuracy is the equal-weight mean of per-length-pair accuracies").
- `at_lengths(table)`: accuracy at each L, the equal-weight mean of the pairs whose larger entry
  is L (for division, the dividend's length: its first entry is never the smaller).
- `families(table)`: each structural family's item-level accuracy, with its reference: its
  complement, the accuracy of the uniform-sample problems outside the family (by their
  `families` descriptor) at the family's length pairs, each pair weighing as many times as the
  family has problems there; a pair with no such uniform-sample problem is dropped from both
  sides and listed.
- `pair_sizes(table)`: how many uniform-sample problems each length pair has.
- `over_correct(table, column)`: the mean of a measurement over the correct uniform-sample
  problems, without equal weighting, and how many there are (teacher agreement; efficiency).
- `merged(table, longer)`: the table with each problem that was run again under the longer step
  limit taking its second result.
- `within(table, limits)`: the table scored at other step limits: a problem solved in more steps
  than its limit counts as unsolved.
"""

import statistics
from collections.abc import Mapping
from typing import Any

__all__ = [
    "at_lengths",
    "by_pair",
    "equal_weight",
    "families",
    "merged",
    "over_correct",
    "pair_sizes",
    "within",
]

Table = Mapping[str, Any]


def _places(table: Table, group: str | None) -> list[int]:
    """The places of the table's problems of `group` (every problem for None)."""
    groups = table["descriptors"].get("group") if group is not None else None
    count = len(table["ids"])
    return [place for place in range(count) if groups is None or groups[place] == group]


def by_pair(
    table: Table, *, column: str = "exact", group: str | None = "uniform"
) -> dict[tuple[int, ...], float]:
    """The mean of `column` at each length pair, over the problems of `group` that have a value;
    a pair none of whose problems has one is left out."""
    lengths, values = table["descriptors"]["lengths"], table["measurements"][column]
    held: dict[tuple[int, ...], list[float]] = {}
    for place in _places(table, group):
        if values[place] is not None:
            held.setdefault(tuple(lengths[place]), []).append(values[place])
    return {pair: statistics.fmean(found) for pair, found in held.items()}


def pair_sizes(table: Table, *, group: str | None = "uniform") -> dict[tuple[int, ...], int]:
    """How many problems of `group` each length pair has."""
    lengths = table["descriptors"]["lengths"]
    sizes: dict[tuple[int, ...], int] = {}
    for place in _places(table, group):
        pair = tuple(lengths[place])
        sizes[pair] = sizes.get(pair, 0) + 1
    return sizes


def equal_weight(
    table: Table, *, column: str = "exact", group: str | None = "uniform"
) -> float | None:
    """The mean over length pairs of each pair's mean; None with no pair."""
    pairs = by_pair(table, column=column, group=group)
    return statistics.fmean(pairs.values()) if pairs else None


def at_lengths(
    table: Table, *, column: str = "exact", group: str | None = "uniform"
) -> dict[int, float]:
    """The value at each L: the mean, each pair weighing the same, of the pairs whose larger
    entry is L, in order of L."""
    held: dict[int, list[float]] = {}
    for pair, value in by_pair(table, column=column, group=group).items():
        held.setdefault(max(pair), []).append(value)
    return {length: statistics.fmean(found) for length, found in sorted(held.items())}


def families(
    table: Table, *, uniform: str = "uniform", group: str = "group", family: str = "family"
) -> dict[str, dict[str, Any]]:
    """Each structural family against its complement:
    {family: {accuracy, reference, n, kept, dropped}}, in the order the families are first met.
    The reference, at each length pair where the family has problems, is the accuracy of the
    uniform-sample problems there whose `families` descriptor doesn't hold the family, weighed
    by the family's problems at the pair. A pair with no such problem is dropped from both sides:
    `dropped` lists them, `n` counts the family's problems and `kept` those left; with none left,
    accuracy and reference are None. `group` and `family` name the descriptors (a figure's
    settings may rename them).

    Raises:
        ValueError: The table has targeted problems but no `families` descriptor, naming it.
    """
    exact, descriptors = table["measurements"]["exact"], table["descriptors"]
    lengths = [tuple(pair) for pair in descriptors["lengths"]]
    members: dict[str, list[int]] = {}
    for place, kind in enumerate(descriptors[group]):
        own = descriptors[family][place]
        if kind != uniform and own is not None:
            members.setdefault(own, []).append(place)
    if members and "families" not in descriptors:
        raise ValueError(
            f"the table {table['final']!r} has targeted problems but no `families` "
            "descriptor: a family's complement needs each uniform-sample problem's families"
        )
    held = descriptors.get("families", [])
    wide = [place for place, kind in enumerate(descriptors[group]) if kind == uniform]
    found: dict[str, dict[str, Any]] = {}
    for name, places in members.items():
        outside: dict[tuple[int, ...], list[float]] = {}
        for place in wide:
            if name not in (held[place] or ()) and exact[place] is not None:
                outside.setdefault(lengths[place], []).append(exact[place])
        kept = [place for place in places if lengths[place] in outside]
        dropped = sorted({lengths[place] for place in places if lengths[place] not in outside})
        found[name] = {
            "accuracy": statistics.fmean(exact[place] for place in kept) if kept else None,
            "reference": statistics.fmean(statistics.fmean(outside[lengths[place]])
                                          for place in kept) if kept else None,
            "n": len(places),
            "kept": len(kept),
            "dropped": dropped,
        }  # fmt: skip
    return found


def over_correct(
    table: Table, column: str, *, group: str | None = "uniform"
) -> tuple[float | None, int]:
    """The mean of `column` over the correct problems of `group`, each problem weighing the
    same, and how many correct problems there are; None with none."""
    exact, values = table["measurements"]["exact"], table["measurements"][column]
    correct = [place for place in _places(table, group) if exact[place] == 1]
    held = [values[place] for place in correct if values[place] is not None]
    return (statistics.fmean(held) if held else None), len(correct)


def merged(table: Table, longer: Table | None) -> dict[str, Any]:
    """`table` with each problem of `longer` (the problems that reached the step limit, run
    again under the longer step limit) taking the measurements of its second run; the other
    problems, and every descriptor, are as they were. None: the table itself.

    Raises:
        ValueError: `longer` holds a problem the table doesn't, naming it.
    """
    measurements = {name: list(values) for name, values in table["measurements"].items()}
    if longer is not None:
        place_of = {identity: place for place, identity in enumerate(table["ids"])}
        unknown = [identity for identity in longer["ids"] if identity not in place_of]
        if unknown:
            raise ValueError(
                f"the longer results {longer['final']!r} hold problems {table['final']!r} "
                f"doesn't: {', '.join(unknown[:3])}"
            )
        for row, identity in enumerate(longer["ids"]):
            for name, values in longer["measurements"].items():
                measurements[name][place_of[identity]] = values[row]
    return {**table, "measurements": measurements}


def within(table: Table, limits: Mapping[str, float]) -> dict[str, Any]:
    """`table` scored at other step limits: a problem is solved when it was solved in
    at most its limit's steps, `limits` by problem id.

    Raises:
        ValueError: A problem with no step limit, naming it.
    """
    missing = [identity for identity in table["ids"] if identity not in limits]
    if missing:
        raise ValueError(f"no step limit for {', '.join(missing[:3])} of {table['final']!r}")
    held = table["measurements"]
    exact = [
        int(solved == 1 and steps <= limits[identity])
        for identity, solved, steps in zip(table["ids"], held["exact"], held["steps"], strict=True)
    ]
    return {**table, "measurements": {**held, "exact": exact}}
