"""Plans: what to build, in generic terms.

A collection specification (data/specifications/) is expanded (study/sets/expand.py) into a
`Plan`: for each task, the collections to build in order, each made of groups, each group of
cells. A cell is where a sampler draws (such as `{"lengths": (2, 3)}`) and how many problems it
gets. Nothing here names arithmetic: the task supplies samplers, constraints and enumeration
through `SamplingTask`.

    allocate(50, three_cells, seed)   # 17, 17 and 16; the seed picks which cells get the extra
    group_seed(2026, "addition", seed_label("in-range/uniform"))   # "interpolation/broad"
"""

import random
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from ssapling.data import Sampler
from ssapling.tasks import Instance
from ssapling.train import derive_seed

__all__ = [
    "SEED_LABELS",
    "Cell",
    "CollectionPlan",
    "ConstructionError",
    "Group",
    "Plan",
    "SamplingTask",
    "allocate",
    "cell_label",
    "derived",
    "group_seed",
    "propose",
    "seed_label",
    "unreserved_problems",
]


class ConstructionError(Exception):
    """A collection can't be built as planned: a cell with no example, an exhausted proposal
    limit, or a count that can't be reached. It is a construction error, never a reason to repeat
    problems, borrow from another group, or narrow eligibility."""


@dataclass(frozen=True)
class Cell:
    """Where a sampler draws, how many problems it gets there, and tags for each of them."""

    params: Mapping[str, Any]
    count: int
    tags: Mapping[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        """The cell's name in seeds, manifests and errors: "lengths=2,3"."""
        return cell_label(self.params)


@dataclass(frozen=True)
class Group:
    """A separately sampled group: one sampler and its settings, over cells.

    Attributes:
        name: Its name within the collection, such as "targeted/isolated-carry".
        sampler: A sampler name the task knows.
        settings: The sampler's settings, besides each cell's params.
        cells: The cells, in order.
        tags: Copied into each item's descriptors (with the cell's own tags).
        seed: Every draw's seed comes from it and the cell's label.
    """

    name: str
    sampler: str
    settings: Mapping[str, Any]
    cells: tuple[Cell, ...]
    tags: Mapping[str, Any]
    seed: int


@dataclass(frozen=True)
class CollectionPlan:
    """One collection: its groups, whether it is a holdout's, and the groupings it reports."""

    name: str
    holdout: bool
    groups: tuple[Group, ...]
    report: tuple[str, ...] = ()


@dataclass(frozen=True)
class Plan:
    """Everything a build and a teacher pass need.

    Attributes:
        seed: The root seed every group's seed is derived from.
        tasks: Each task's name and where it is, as MODULE:NAME.
        conditions: The teacher pass's conditions, by name, as workspace settings.
        l_u: The declared L_u, which the holdout's teacher pass must find.
        teacher: The teacher's settings, which T_teach depends on.
        pass_budget: The teacher pass's step limit: generous, since running out fails.
        teacher_checks: Each task's edge-case check settings file, run by the pass.
        holdout_purpose: The one purpose that opens a holdout's collections.
        proposal_limit: How many proposals a sampler may make for one problem.
        collections: Each task's collections, in build order.
        unreserved: Each task's unreserved collections (enumerated, open to training): name to
            the cells enumerated; a cell naming `ids` keeps only those.
        against: Collections of other parts of the same root whose sources a round's part avoids
            and its verification checks against: part name to collection names. A later part's
            draw names the earlier parts' here.
    """

    seed: int
    tasks: Mapping[str, str]
    conditions: Mapping[str, Mapping[str, Any]]
    l_u: int
    teacher: Mapping[str, Any]
    pass_budget: Mapping[str, Any]
    teacher_checks: Mapping[str, str]
    holdout_purpose: str
    proposal_limit: int
    collections: Mapping[str, tuple[CollectionPlan, ...]]
    unreserved: Mapping[str, Mapping[str, tuple[Mapping[str, Any], ...]]]
    against: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


class SamplingTask(Protocol):
    """What data asks of a task, besides being a SSAPling source (`generate`)."""

    def generate(self, *, params: Mapping[str, Any] | None = None, seed: int) -> Instance:
        """A problem at `params`, from `seed`."""
        ...

    def sampler(self, name: str, settings: Mapping[str, Any]) -> Sampler:
        """The sampler `name`, drawing at the cell its settings give."""
        ...

    def possible(self, name: str, settings: Mapping[str, Any], params: Mapping[str, Any]) -> bool:
        """Whether the sampler `name` can draw anything at `params`, by constraints alone."""
        ...

    def every_problem(self, params: Mapping[str, Any]) -> Iterator[Instance]:
        """Every valid problem at `params`, in a fixed order."""
        ...

    def instance(self, inputs: Mapping[str, Any]) -> Instance:
        """The instance whose inputs are `inputs`, made afresh."""
        ...

    def families(self, inputs: Mapping[str, Any]) -> tuple[str, ...]:
        """The problem's structural labels, from the task's procedure."""
        ...


def unreserved_problems(task: SamplingTask, params: Mapping[str, Any]) -> Iterator[Instance]:
    """Every problem at an unreserved cell, in the task's order; when the cell names `ids` (a
    sample), only those."""
    ids = params.get("ids")
    kept = None if ids is None else set(ids)
    given = {key: value for key, value in params.items() if key != "ids"}
    return (i for i in task.every_problem(given) if kept is None or i.id in kept)


def cell_label(params: Mapping[str, Any]) -> str:
    """A cell's params as a short stable name: {"lengths": (2, 3)} is "lengths=2,3"."""
    parts = []
    for key in sorted(params):
        value = params[key]
        shown = ",".join(map(str, value)) if isinstance(value, list | tuple) else str(value)
        parts.append(f"{key}={shown}")
    return ";".join(parts)


def allocate(count: int, cells: Sequence[Mapping[str, Any]], seed: int) -> tuple[Cell, ...]:
    """`count` split as evenly as possible over `cells`, in their order: each gets the floor or
    the ceiling of count / len(cells), and the seed chooses which get the extra.

    Raises:
        ValueError: `count` is negative, or there are no cells for a positive count.
    """
    if count < 0:
        raise ValueError(f"a count can't be negative; got {count}")
    if not cells:
        if count:
            raise ValueError(f"{count} problems have no cells to go to")
        return ()
    base, extra = divmod(count, len(cells))
    lucky = set(random.Random(seed).sample(range(len(cells)), extra))
    return tuple(
        Cell(dict(params), base + (1 if i in lucky else 0)) for i, params in enumerate(cells)
    )


# The seed labels: each set or group name that reaches a seed, with the label its seeds are
# derived from. The labels keep their original strings so that every set and every run draws the
# same random numbers. Only the set generator and the training stream read this table.
SEED_LABELS = {
    "in-range": "interpolation",
    "longer-length": "extrapolation",
    "shortest": "memorisation",
    "shortest-sample": "memorisation-sample",
    **{f"validation-L{k}": f"monitoring-L{k}" for k in range(2, 6)},
    "holdout": "extension",
    "uniform": "broad",
    "targeted": "structural",
}


def seed_label(name: str) -> str:
    """The label `name` gives a seed: each of its parts between slashes as `SEED_LABELS` has it,
    so "in-range/targeted/isolated-carry" gives "interpolation/structural/isolated-carry"."""
    return "/".join(SEED_LABELS.get(part, part) for part in name.split("/"))


def group_seed(root: int, task: str, name: str) -> int:
    """A group's seed, from the root seed, its task and its name alone, so adding or moving
    another group changes nothing here. It is the derivation SSAPling's `RunContext.seed` uses for
    a named sub-seed."""
    return derived(root, f"{task}/{name}")


def derived(root: int, name: str) -> int:
    """The seed named `name` under `root`: SSAPling's `derive_seed`, the rule its runs use."""
    return derive_seed(root, name)


def propose[T](
    draw: Callable[[random.Random], T],
    accept: Callable[[T], bool],
    rng: random.Random,
    *,
    limit: int,
    what: str,
) -> T:
    """The first of up to `limit` proposals that `accept` takes.

    Raises:
        ConstructionError: None of `limit` proposals was accepted; the message names `what`
            (the group and cell) and the limit.
    """
    for _ in range(limit):
        proposal = draw(rng)
        if accept(proposal):
            return proposal
    raise ConstructionError(f"{what}: no proposal was accepted in {limit} proposals")
