"""The paper's rules, turning a specification of its sets into a generic plan.

The rules, from the paper's description of how the sets are drawn:
- **uniform:** a cell for every length pair in the range with a valid problem, the shortest
  problems' excluded; 20 each, 5 at (2, 2) in the in-range set;
- **targeted:** a group for every family the bundle's constraints allow at some pair with
  L >= 3; its 50 split as evenly as possible over those pairs, the extra cells chosen by seed;
- **supplementary division:** 60 uniform over the a < b pairs, 30 shared-prefix and 30
  small-difference over the equal-length pairs, each split the same way;
- **validation:** band k is the range's pairs with L = k, the shortest problems' excluded, so
  band 2 is (2, 2) alone; each band is its own collection. A band entry with `stratified: true`
  gives each band one `signatures` group: the band's count split as evenly as possible over its
  pairs, then each pair's share over the signatures the bundle's survey finds there, the extras
  by seed, as one cell per (pair, signature) with a count;
- **overlap:** an entry with `matches` repeats each collection it names, built before it, group
  for group and cell for cell, with its own name and seeds;
- **samples:** a fixed stratified sample of an unreserved collection, for validation: `each`
  problems of every kind (`kind`), drawn by seed, as cells naming the ids they keep. It adds no
  band and excludes no pair.

A `reseed` entry, {collection: {operation: n}}, derives that collection's group seeds for that
operation from each group's name with `#reseed{n}` added, leaving allocations, and so every
count, as they were.

Every seed is derived from a name's seed label (`seed_label`). The seed labels keep their
original strings so that every set draws the same random numbers: "in-range/uniform" seeds as
"interpolation/broad".

An `against` entry, {part: [collection, ...]}, names collections of other parts of the same root
(earlier rounds' draws) whose sources the build avoids and verification checks against: a later
round's draw shares no source with the earlier ones.

Supplementary division and overlap are supported, though none of the paper's specifications uses
them.

Sampler groups are generated here, never listed by hand. Every entry is checked, and anything
unknown, negative or empty is refused, naming it.
"""

import random
from collections.abc import Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from ssapling.core import load_config, validate_settings

from ssap_arithmetic.bundles.arithmetic import sampling
from ssap_arithmetic.bundles.arithmetic.families import FAMILIES
from ssap_arithmetic.data.membership import is_holdout
from ssap_arithmetic.data.plan import (
    Cell,
    CollectionPlan,
    Group,
    Plan,
    allocate,
    derived,
    group_seed,
    seed_label,
)
from ssap_arithmetic.data.stream import Band
from ssap_arithmetic.environments import WorkspaceSettings
from ssap_arithmetic.tasks import load_task

__all__ = ["SpecificationError", "expand", "kind", "load_specification", "training_bands"]

TOP = {
    "seed", "operations", "conditions", "l_u", "teacher", "pass_budget", "teacher_checks",
    "holdout_purpose", "proposal_limit", "ranges", "unreserved", "samples", "build", "reseed",
    "against",
}  # fmt: skip
ENTRY = {
    "ranges",
    "bands",
    "uniform",
    "targeted",
    "supplementary",
    "holdout",
    "matches",
    "report",
    "stratified",
}
SUPPLEMENTARY = {
    "uniform": "supplementary-uniform",
    "shared-prefix": "shared-prefix",
    "small-difference": "small-difference",
}


class SpecificationError(ValueError):
    """A specification that can't be expanded; the message names the entry."""


def load_specification(path: str | Path) -> dict[str, Any]:
    """The specification file, as plain values."""
    return load_config(Path(path))


def expand(spec: Mapping[str, Any]) -> Plan:
    """The plan the specification describes.

    Raises:
        SpecificationError: An unknown, negative or empty entry, named.
    """
    _keys(spec, TOP, "the specification")
    root = _count(spec["seed"], "seed")
    tasks = {operation: _task(operation, where) for operation, where in spec["operations"].items()}
    reseed = _reseed(spec)
    excluded = {
        tuple(pair)
        for entry in spec["unreserved"].values()
        for pair in entry["lengths"]
    }  # fmt: skip
    collections: dict[str, tuple[CollectionPlan, ...]] = {}
    for operation, task in tasks.items():
        built: list[CollectionPlan] = []
        for name, entry in spec["build"].items():
            made = _collection(spec, operation, task, name, entry, built, excluded, root)
            if (name, operation) in reseed:
                salt = f"#reseed{reseed[name, operation]}"
                made = [_reseeded(plan, task.name, root, salt) for plan in made]
            built += made
        collections[task.name] = tuple(built)
    _check_reports(spec, tasks, collections)
    l_u = _count(spec["l_u"], "l_u")
    return Plan(
        seed=root,
        tasks={task.name: spec["operations"][op] for op, task in tasks.items()},
        conditions={
            name: _condition(name, settings, l_u) for name, settings in spec["conditions"].items()
        },
        l_u=l_u,
        teacher=dict(spec["teacher"]),
        pass_budget=dict(spec["pass_budget"]),
        teacher_checks={tasks[op].name: path for op, path in spec["teacher_checks"].items()},
        holdout_purpose=str(spec["holdout_purpose"]),
        proposal_limit=_count(spec["proposal_limit"], "proposal_limit"),
        collections=collections,
        unreserved={task.name: _unreserved(spec, op, task, root) for op, task in tasks.items()},
        against=_against(spec),
    )


def training_bands(spec: Mapping[str, Any], operation: str, task: Any) -> dict[str, Band]:
    """The paper's training bands for one operation:
    - "L2" to "L5": the formation pairs with L = k that aren't the shortest problems', so band 2
      is (2, 2) alone;
    - each unreserved collection (the shortest problems) as a band of its problems, drawn in
      passes;
    - "all": the one band of D0, the main curriculum: every formation pair, the shortest
      problems' included.
    """
    pairs = _pairs(spec, "formation", operation, "training")
    excluded = {tuple(p) for entry in spec["unreserved"].values() for p in entry["lengths"]}
    valid = [p for p in pairs if task.possible("uniform", {}, {"lengths": p})]
    bands = {
        f"L{k}": Band(
            f"L{k}", cells=tuple({"lengths": p} for p in valid if max(p) == k and p not in excluded)
        )
        for k in sorted({max(p) for p in valid})
        if any(max(p) == k and p not in excluded for p in valid)
    }
    for name, entry in spec["unreserved"].items():
        items = tuple(
            i for pair in entry["lengths"] for i in task.every_problem({"lengths": tuple(pair)})
        )
        bands[name] = Band(name, items=items)
    bands["all"] = Band("all", cells=tuple({"lengths": p} for p in valid))
    return bands


def kind(operation: str, instance: Any) -> tuple[Any, ...]:
    """A problem's kind for a sample: its length pair, its structural families, its
    answer's digit count (the quotient's for division), and whether it is a special case (an
    operand of 0, a factor or divisor of 1, a zero difference). The bundle's `sampling.kind`
    defines it once."""
    return sampling.kind(operation, instance.inputs["a"], instance.inputs["b"])


# Unreserved collections and their samples, for one operation


def _unreserved(
    spec: Mapping[str, Any], operation: str, task: Any, root: int
) -> dict[str, tuple[dict[str, Any], ...]]:
    """The operation's unreserved collections, each cell `{lengths}`, then its samples, each
    cell `{lengths, ids}`."""
    collections: dict[str, tuple[dict[str, Any], ...]] = {
        name: tuple({"lengths": tuple(pair)} for pair in entry["lengths"])
        for name, entry in spec["unreserved"].items()
    }
    for name, entry in spec.get("samples", {}).items():
        where = f"samples.{name}"
        _keys(entry, {"of", "each"}, where)
        if entry.get("of") not in spec["unreserved"]:
            raise SpecificationError(
                f"{where}.of: {entry.get('of')!r} is no unreserved collection; they are "
                f"{', '.join(spec['unreserved'])}"
            )
        each = _count(entry.get("each"), f"{where}.each")
        rng = random.Random(derived(root, f"{task.name}/{seed_label(name)}/sample"))
        cells = collections[entry["of"]]
        kinds: dict[tuple[Any, ...], list[str]] = {}
        for params in cells:
            for instance in task.every_problem(params):
                kinds.setdefault(kind(operation, instance), []).append(instance.id)
        kept = {
            i
            for ids in kinds.values()
            for i in (ids if len(ids) <= each else rng.sample(ids, each))
        }
        collections[name] = tuple(
            {
                "lengths": params["lengths"],
                "ids": tuple(i.id for i in task.every_problem(params) if i.id in kept),
            }
            for params in cells
        )
    return collections


# One collection entry, for one operation


def _collection(
    spec: Mapping[str, Any],
    operation: str,
    task: Any,
    name: str,
    entry: Mapping[str, Any],
    built: list[CollectionPlan],
    excluded: set[tuple[int, int]],
    root: int,
) -> list[CollectionPlan]:
    where = f"build.{name}"
    _keys(entry, ENTRY, where)
    holdout = bool(entry.get("holdout", False))
    report = tuple(entry.get("report", ()))
    if "matches" in entry:
        return [
            _overlap(task, name, part, built, holdout, report, root, where)
            for part in entry["matches"]
        ]
    pairs = _pairs(spec, entry["ranges"], operation, where)
    pairs = [p for p in pairs if p not in excluded]
    if "bands" in entry:
        stratified = entry.get("stratified", False)
        if not isinstance(stratified, bool):
            raise SpecificationError(
                f"{where}.stratified: expected true or false; got {stratified!r}"
            )
        return [
            _band(
                task,
                name,
                int(k),
                _count(n, f"{where}.bands.{k}"),
                pairs,
                holdout,
                report,
                root,
                where,
                stratified,
            )
            for k, n in entry["bands"].items()
        ]
    groups: list[Group] = []
    if "uniform" in entry:
        groups.append(_uniform(task, name, entry["uniform"], pairs, root, f"{where}.uniform"))
    if "targeted" in entry:
        groups += _targeted(task, name, entry["targeted"], pairs, root, f"{where}.targeted")
    for sampled, settings in entry.get("supplementary", {}).items():
        if sampled == operation:
            groups += _supplementary(task, name, settings, root, f"{where}.supplementary.{sampled}")
    return [CollectionPlan(name, holdout, tuple(groups), report)]


def _uniform(
    task: Any,
    name: str,
    entry: Mapping[str, Any],
    pairs: list[tuple[int, int]],
    root: int,
    where: str,
) -> Group:
    _keys(entry, {"each", "2x2"}, where)
    each = _count(entry["each"], f"{where}.each")
    small = _count(entry.get("2x2", each), f"{where}.2x2")
    valid = [p for p in pairs if task.possible("uniform", {}, {"lengths": p})]
    cells = tuple(Cell({"lengths": p}, small if p == (2, 2) else each) for p in valid)
    return Group(
        "uniform",
        "uniform",
        {},
        cells,
        {"collection": name, "group": "uniform"},
        group_seed(root, task.name, seed_label(f"{name}/uniform")),
    )


def _targeted(
    task: Any,
    name: str,
    entry: Mapping[str, Any],
    pairs: list[tuple[int, int]],
    root: int,
    where: str,
) -> list[Group]:
    _keys(entry, {"each", "min_L"}, where)
    each = _count(entry["each"], f"{where}.each")
    shortest = _count(entry["min_L"], f"{where}.min_L")
    groups = []
    for family, _ in FAMILIES[task.operation]:
        allowed = [
            {"lengths": p}
            for p in pairs
            if max(p) >= shortest and task.possible("family", {"family": family}, {"lengths": p})
        ]
        if not allowed:  # possible nowhere in this region: no group
            continue
        group = f"targeted/{family}"
        label = seed_label(f"{name}/{group}")
        cells = allocate(each, allowed, derived(root, f"{task.name}/{label}/allocate"))
        tags = {"collection": name, "group": "targeted", "family": family}
        groups.append(
            Group(
                group,
                "family",
                {"family": family},
                cells,
                tags,
                group_seed(root, task.name, label),
            )
        )
    return groups


def _supplementary(
    task: Any, name: str, entry: Mapping[str, Any], root: int, where: str
) -> list[Group]:
    _keys(entry, {"lengths", *SUPPLEMENTARY}, where)
    low, high = entry["lengths"]
    groups = []
    for key in (k for k in entry if k != "lengths"):  # in the order the entry gives them
        sampler = SUPPLEMENTARY[key]
        count = _count(entry[key], f"{where}.{key}")
        pairs = [(la, lb) for la in range(low, high + 1) for lb in range(low, high + 1)]
        allowed = [{"lengths": p} for p in pairs if task.possible(sampler, {}, {"lengths": p})]
        if not allowed:
            raise SpecificationError(f"{where}.{key}: no length pair from {low} to {high} digits")
        group = f"supplementary/{key}"
        label = seed_label(f"{name}/{group}")
        cells = tuple(
            replace(
                cell, tags={"equal_lengths": cell.params["lengths"][0] == cell.params["lengths"][1]}
            )
            for cell in allocate(count, allowed, derived(root, f"{task.name}/{label}/allocate"))
        )
        groups.append(
            Group(
                group,
                sampler,
                {},
                cells,
                {"collection": name, "group": group},
                group_seed(root, task.name, label),
            )
        )
    return groups


def _band(
    task: Any,
    name: str,
    k: int,
    count: int,
    pairs: list[tuple[int, int]],
    holdout: bool,
    report: tuple[str, ...],
    root: int,
    where: str,
    stratified: bool,
) -> CollectionPlan:
    collection = f"{name}-L{k}"
    label = seed_label(collection)
    allowed = [
        {"lengths": p}
        for p in pairs
        if max(p) == k and task.possible("uniform", {}, {"lengths": p})
    ]
    if count and not allowed:
        raise SpecificationError(f"{where}.bands.{k}: no length pair has L = {k}")
    cells = allocate(count, allowed, derived(root, f"{task.name}/{label}/band/allocate"))
    if not stratified:
        tags = {"collection": collection, "group": "band", "band": k}
        seed = group_seed(root, task.name, f"{label}/band")
        return CollectionPlan(
            collection, holdout, (Group("band", "uniform", {}, cells, tags, seed),), report
        )
    split = []
    for cell in cells:
        pair = tuple(cell.params["lengths"])
        options = [
            {"lengths": pair, "families": f} for f in sampling.signatures(task.operation, pair)
        ]
        seed = derived(root, f"{task.name}/{label}/{pair[0]}x{pair[1]}/signatures/allocate")
        split += [c for c in allocate(cell.count, options, seed) if c.count]
    tags = {"collection": collection, "group": "signatures", "band": k}
    seed = group_seed(root, task.name, f"{label}/signatures")
    group = Group("signatures", "signature", {}, tuple(split), tags, seed)
    return CollectionPlan(collection, holdout, (group,), report)


def _overlap(
    task: Any,
    name: str,
    part: str,
    built: list[CollectionPlan],
    holdout: bool,
    report: tuple[str, ...],
    root: int,
    where: str,
) -> CollectionPlan:
    counterpart = [c for c in built if c.name == part]
    if not counterpart:
        raise SpecificationError(f"{where}.matches: {part!r} isn't built before {name!r}")
    collection = f"{name}-{part}"
    groups = tuple(
        replace(
            g,
            tags={**g.tags, "collection": collection, "part": part},
            seed=group_seed(
                root, task.name, f"{seed_label(name)}-{seed_label(part)}/{seed_label(g.name)}"
            ),
        )
        for g in counterpart[0].groups
    )
    return CollectionPlan(collection, holdout, groups, report)


def _reseeded(plan: CollectionPlan, task: str, root: int, salt: str) -> CollectionPlan:
    """Every group's seed from its own name (as the builders above derive it) with `salt` added."""
    groups = tuple(
        replace(g, seed=group_seed(root, task, seed_label(f"{plan.name}/{g.name}") + salt))
        for g in plan.groups
    )
    return replace(plan, groups=groups)


def _reseed(spec: Mapping[str, Any]) -> dict[tuple[str, str], int]:
    """The reseed entry, as {(collection, operation): n}; refused, naming the entry, if it names
    a collection or operation the specification doesn't have, or n isn't 1 or more."""
    entry = spec.get("reseed", {})
    _keys(entry, spec["build"], "reseed")
    found: dict[tuple[str, str], int] = {}
    for name, operations in entry.items():
        _keys(operations, spec["operations"], f"reseed.{name}")
        for operation, n in operations.items():
            if _count(n, f"reseed.{name}.{operation}") == 0:
                raise SpecificationError(f"reseed.{name}.{operation}: expected 1 or more; got 0")
            found[name, operation] = n
    return found


def _against(spec: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    """The against entry, {part: (collection, ...)}: the earlier draws a round's build avoids.
    Refused, naming the entry, unless each part names a list of one or more collection names; a
    holdout is refused, since a round's build never opens one."""
    entry = spec.get("against", {})
    if not isinstance(entry, Mapping):
        raise SpecificationError(f"against: expected a mapping, got {entry!r}")
    found: dict[str, tuple[str, ...]] = {}
    for part, names in entry.items():
        where = f"against.{part}"
        if is_holdout(str(part)):
            raise SpecificationError(f"{where}: a round's build never opens a holdout")
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise SpecificationError(f"{where}: expected a list of collection names, got {names!r}")
        found[str(part)] = tuple(names)
    return found


# Ranges, tasks, conditions and checks


def _pairs(
    spec: Mapping[str, Any], range_name: str, operation: str, where: str
) -> list[tuple[int, int]]:
    ranges = spec["ranges"]
    if range_name not in ranges:
        raise SpecificationError(f"{where}.ranges: no range {range_name!r}")
    found = [entry for key, entry in ranges[range_name].items() if operation in key]
    if not found:
        raise SpecificationError(f"ranges.{range_name}: nothing for operation {operation!r}")
    (entry,) = found
    if "L" in entry:
        low, high = entry["L"]
        pairs = [
            (la, lb)
            for la in range(1, high + 1)
            for lb in range(1, high + 1)
            if low <= max(la, lb) <= high
        ]
    else:
        pairs = [
            (la, lb)
            for la in range(entry["a"][0], entry["a"][1] + 1)
            for lb in range(entry["b"][0], entry["b"][1] + 1)
        ]
    if not pairs:
        raise SpecificationError(f"ranges.{range_name}: no length pair for {operation!r}")
    return pairs


def _task(operation: str, where: str) -> Any:
    task = load_task(where)
    if getattr(task, "operation", None) != operation:
        raise SpecificationError(
            f"operations: {operation!r} names {where}, whose operation is "
            f"{getattr(task, 'operation', None)!r}"
        )
    return task


def _condition(name: str, settings: Mapping[str, Any], l_u: int) -> dict[str, Any]:
    condition = dict(settings)
    if condition.get("utterances") == "U1":
        condition["max_utterance_length"] = l_u
    try:
        validate_settings(WorkspaceSettings, {**condition, "step_limit": {"steps": 1}})
    except Exception as error:
        raise SpecificationError(f"conditions.{name}: {error}") from None
    return condition


def _check_reports(
    spec: Mapping[str, Any],
    tasks: Mapping[str, Any],
    collections: Mapping[str, tuple[CollectionPlan, ...]],
) -> None:
    """Every declared grouping must be a tag some item of its collection carries."""
    for name, entry in spec["build"].items():
        carried: set[str] = set()
        for task in tasks.values():
            example = next(task.every_problem({"lengths": (1, 1)}))
            for plan in collections[task.name]:
                if plan.name == name or plan.name.startswith(f"{name}-"):
                    carried |= set(example.descriptors)
                    for g in plan.groups:
                        if g.cells:
                            carried |= set(g.tags) | {t for c in g.cells for t in c.tags}
        for grouping in entry.get("report", ()):
            if grouping not in carried:
                raise SpecificationError(
                    f"build.{name}.report: {grouping!r} is no tag its items carry"
                )


def _keys(entry: Mapping[str, Any], known: Iterable[str], where: str) -> None:
    if not isinstance(entry, Mapping):
        raise SpecificationError(f"{where}: expected a mapping, got {entry!r}")
    unknown = sorted(set(entry) - set(known))
    if unknown:
        raise SpecificationError(f"{where}: unknown {', '.join(map(repr, unknown))}")


def _count(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SpecificationError(f"{where}: expected a whole number, 0 or more; got {value!r}")
    return value
