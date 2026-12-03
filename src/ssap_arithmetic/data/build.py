"""The builder: a plan's collections drawn, tagged and written.

For each task, in the plan's order, it does three things:
1. **confirms eligibility:** one example from every cell of every group, before any source is
   reserved; a cell with none is a construction error, never a reason to narrow eligibility;
2. **draws:** each cell with SSAPling's `Collections.build`, all into one `Collections`, so a
   source drawn once (in either operand order: the source key sorts them) is never drawn again.
   A holdout's build starts from the baseline's stores, so its sources avoid theirs; any other
   build never opens a holdout's directory. A build whose plan names `against` starts from those
   collections of those parts instead: each source they hold is reserved once, as one held-out
   collection, since two earlier draws may share a source and SSAPling refuses a source reserved
   twice. So a later part's draw avoids the earlier parts';
3. **writes,** only once everything is drawn: one SSAPling `RecordStore` per task, every
   collection held out; `manifest.json`, with each collection's groups, cells, counts and report
   groupings and every file's sha256; and `reserved.txt`, the digests of every source held out.
   Only the plan's own collections are written: nothing of the `against` collections.

The part is a folder of the root: a holdout, whose name begins "holdout" (`holdout-1`, the first
holdout; `holdout-2`, the second: `membership.is_holdout`), for a holdout's collections, and any
other name for a round's part, one part per round's draw:

    build(plan, Path("data"), part="baseline")
    build(plan, Path("data"), part="holdout-1")
    build(redesign, Path("data"), part="redesign")   # against earlier draws
"""

import dataclasses
import hashlib
import json
import random
from collections.abc import Hashable, Mapping
from pathlib import Path
from typing import Any

from ssapling.data import Collections, Drawn, RecordStore, SourceExhaustedError

from ssap_arithmetic.tasks import load_task

from .membership import digest, is_holdout
from .plan import (
    Cell,
    CollectionPlan,
    ConstructionError,
    Group,
    Plan,
    SamplingTask,
    derived,
    seed_label,
)

__all__ = ["MANIFEST", "RESERVED", "build", "checksums", "loaded_tasks"]

MANIFEST = "manifest.json"
RESERVED = "reserved.txt"


def build(
    plan: Plan,
    root: Path,
    *,
    part: str,
    tasks: Mapping[str, SamplingTask] | None = None,
    max_draws: int = 1000,
) -> None:
    """Build the plan's holdout collections under `root / part` for a holdout (its name begins
    "holdout"), or its other collections for any other part.

    Args:
        plan: What to build.
        root: The collections' directory, holding `baseline/`, `holdout-1/` and any other part.
        part: A holdout ("holdout-1", "holdout-2"), or a round's part ("baseline",
            "redesign").
        tasks: The tasks by name; loaded from the plan if not given.
        max_draws: Draws in a row a cell may reject before it is unreachable.

    Raises:
        ConstructionError: A cell with no example, or a count that can't be reached; nothing
            is written.
        LookupError: An `against` collection its part doesn't hold.
        ValueError: `root / part` exists already.
    """
    target = Path(root) / part
    if target.exists():
        raise ValueError(f"{target} exists already; collections are built into a new directory")
    tasks = tasks or loaded_tasks(plan)
    holdout = is_holdout(part)  # any holdout, drawn against the baseline's stores
    drawn: dict[str, dict[str, list[Drawn]]] = {}
    for name in plan.tasks:
        task = tasks[name]
        wanted = [c for c in plan.collections[name] if c.holdout == holdout]
        for collection in wanted:
            for group in collection.groups:
                for cell in group.cells:
                    _confirm(task, plan, collection, group, cell)
        work = (
            RecordStore(Path(root) / "baseline" / name).load_collections(task, source_name=name)
            if holdout
            else _against(task, name, Path(root), plan.against)
        )
        drawn[name] = {c.name: _collection(task, plan, c, work, max_draws) for c in wanted}
    _write(plan, target, tasks, drawn, holdout)


def loaded_tasks(plan: Plan) -> dict[str, Any]:
    """The plan's tasks, loaded by name."""
    return {name: load_task(where) for name, where in plan.tasks.items()}


def checksums(directory: Path, *, skip: tuple[str, ...] = ()) -> dict[str, str]:
    """The sha256 of every file under `directory`, by its path relative to it with forward
    slashes, sorted; files named in `skip` (relative paths) left out. The one checksum routine:
    the manifest and verification's check of a stored part (`verify.stale`) both use it."""
    found = {}
    for path in sorted(p for p in Path(directory).rglob("*") if p.is_file()):
        relative = path.relative_to(directory).as_posix()
        if relative not in skip:
            found[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


def _against(
    task: SamplingTask, name: str, root: Path, against: Mapping[str, tuple[str, ...]]
) -> Collections:
    """A round's part's starting `Collections`: empty, or holding every source of
    the `against` collections once, as one held-out collection named "against".

    Raises:
        LookupError: A part with no store for the task (checked first, so that nothing is made
            there), or a collection its store doesn't hold (SSAPling's, naming it).
    """
    work = Collections(task, source_name=name)
    items: list[Drawn] = []
    seen: set[Hashable] = set()
    for part, names in against.items():
        if not (root / part / name).is_dir():
            raise LookupError(f"against: {root / part} has no store for {name}")
        held = RecordStore(root / part / name).load_collections(task, source_name=name)
        for collection in names:
            for drawn in held.get(collection, purpose="evaluation"):
                if drawn.instance.problem_key not in seen:
                    seen.add(drawn.instance.problem_key)
                    items.append(drawn)
    if items:
        work.add("against", items, held_out=True)
    return work


def _settings(plan: Plan, group: Group, cell: Cell) -> dict[str, Any]:
    return {**group.settings, **cell.params, "limit": plan.proposal_limit}


def _confirm(
    task: SamplingTask, plan: Plan, collection: CollectionPlan, group: Group, cell: Cell
) -> None:
    """One example from the cell, which reserves nothing.

    Raises:
        ConstructionError: The sampler found none within the proposal limit.
    """
    sampler = task.sampler(group.sampler, _settings(plan, group, cell))
    try:
        sampler.draw(seed=derived(group.seed, f"{cell.label}/example"))
    except ConstructionError as error:
        raise ConstructionError(
            f"{_label(collection, group)} at {cell.label}: the constraints allow this cell, "
            f"but no example was found within {plan.proposal_limit} proposals ({error})"
        ) from None


def _collection(
    task: SamplingTask,
    plan: Plan,
    collection: CollectionPlan,
    work: Collections,
    max_draws: int,
) -> list[Drawn]:
    """Every cell of the collection drawn into `work`, which reserves them, and tagged."""
    items: list[Drawn] = []
    for group in collection.groups:
        for cell in group.cells:
            if not cell.count:
                continue
            where = f"{_label(collection, group)} at {cell.label}"
            sampler = task.sampler(group.sampler, _settings(plan, group, cell))
            seed = derived(group.seed, cell.label)
            try:
                cell_items = work.build(
                    f"{where}", sampler=sampler, size=cell.count, seed=seed,
                    max_draws=max_draws,
                )  # fmt: skip
            except SourceExhaustedError:
                found = _available(sampler, _reserved(work), seed, max_draws)
                raise ConstructionError(
                    f"{where}: {cell.count} problems asked for, but only {found} found outside the "
                    f"collections already built (no {max_draws} draws in a row gave another); "
                    "a count is never filled with repeats or another cell's problems"
                ) from None
            except ConstructionError as error:
                raise ConstructionError(f"{where}: {error}") from None
            tags = {**group.tags, **cell.tags}
            items += [
                Drawn(
                    dataclasses.replace(d.instance, descriptors={**d.instance.descriptors, **tags}),
                    d.provenance,
                )
                for d in cell_items
            ]
    return items


def _label(collection: CollectionPlan, group: Group) -> str:
    """The group's name in its items' provenance: its seed label (`seed_label`), such as
    "interpolation/broad" for in-range's uniform group."""
    return seed_label(f"{collection.name}/{group.name}")


def _reserved(work: Collections) -> set[Hashable]:
    return {
        d.instance.problem_key
        for name in work.names()
        for d in work.get(name, purpose="evaluation")
    }


def _available(sampler: Any, reserved: set[Hashable], seed: int, max_draws: int) -> int:
    """How many distinct problems outside `reserved` the sampler gives before `max_draws` draws in
    a row give nothing new: what an unreachable cell found, for its error."""
    rng, found, misses = random.Random(seed), set(), 0
    while misses < max_draws:
        key = sampler.draw(seed=rng.getrandbits(63)).instance.problem_key
        if key in reserved or key in found:
            misses += 1
        else:
            found.add(key)
            misses = 0
    return len(found)


def _write(
    plan: Plan,
    target: Path,
    tasks: Mapping[str, SamplingTask],
    drawn: Mapping[str, Mapping[str, list[Drawn]]],
    holdout: bool,
) -> None:
    """The stores, the membership file and the manifest, in that order (the manifest last, with
    every other file's checksum)."""
    keys = set()
    for name, collections in drawn.items():
        store = RecordStore(target / name)
        out = Collections(tasks[name], source_name=name)
        for collection, items in collections.items():
            out.add(collection, items, held_out=True)
            store.save_collection(out, collection)
            keys |= {d.instance.problem_key for d in items}
    (target / RESERVED).write_bytes("".join(f"{d}\n" for d in sorted(map(digest, keys))).encode())
    manifest = {
        "part": target.name,
        "holdout": holdout,
        "holdout_purpose": plan.holdout_purpose,
        "seed": plan.seed,
        "tasks": {
            name: {
                "task": plan.tasks[name],
                "collections": {
                    c.name: {
                        "report": list(c.report),
                        "groups": {
                            g.name: {cell.label: cell.count for cell in g.cells} for g in c.groups
                        },
                    }
                    for c in plan.collections[name]
                    if c.holdout == holdout
                },
                "unreserved": {}
                if holdout
                else {
                    u: [
                        {k: list(v) if isinstance(v, tuple) else v for k, v in p.items()}
                        for p in cells
                    ]
                    for u, cells in plan.unreserved[name].items()
                },
            }
            for name in drawn
        },
        "files": checksums(target),
    }
    text = json.dumps(manifest, indent=1, ensure_ascii=False) + "\n"
    (target / MANIFEST).write_bytes(text.encode("utf-8"))
