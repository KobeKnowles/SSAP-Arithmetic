"""The design-file format, with its named sub-seeds. The launcher expands what this returns.

A design file declares a paper's design as a full crossing of factors, each run N_max times, in
waves:

    factors: {protocol: [D0, D1], view: [5x5, 9x9]}   # every combination is a configuration
    runs: 10                                          # N_max
    waves: [[1, 3], [4, 5], [6, 10]]                  # first and last run of each, in order
    continuation: "compute only, never results"       # the continuation rule, as text
    seeds: {sources: [initialisation, replay]}        # optional: the named sub-seeds

or, with `groups`, as the groups' crossings instead, each with its own runs:

    groups:                                           # optional: in this order
      - {factors: {view: [9x9]}, runs: 10}            # every protocol at 9x9, runs 1-10
      - {factors: {protocol: [D1], view: [5x5]}, runs: 6}

A factor a group doesn't name takes every level; `factors` still declares each factor's levels
and their order. Run k of every configuration uses seed k, so extending a design never changes a
run already made; a design that declares `first_seed` uses seed first_seed + k - 1 instead, so a
paper's runs and its search's can use seeds apart from each other. Each source's sub-seed is
SSAPling's `derive_seed(seed, name)`: the seed `context.seed(name)` gives in a run with that
root seed. Nothing here names a task.

Or, with `configurations`, as configuration files, each a group (`load_design`):

    configurations:                                   # in this order
      - {file: configs/main.yaml, operations: [addition, subtraction], runs: 10}

where a configuration file holds the configuration's paper name, its factor identifiers and its
learning rate:

    name: main configuration
    factors: {protocol: D0, view: 9x9}                # one level of each factor but `operation`
    learning_rate: 3.0e-4

The entry is the group {operation: its operations, each factor: [the file's level]} with its
runs, named by the file's name without its suffix (`main`), and each of its runs carries
that name and the file's learning rate. The rate isn't a factor: two files with the same factor
identifiers (in two designs) give the same configurations, keys and seeds, at their own rates.

A run's **key** names it outside the code: `run_key`
hashes its configuration and run number, and nothing else, so a key means the same run in any
design. The launcher's lock file and `status` use it.
"""

import hashlib
import itertools
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ssapling.core import load_config, setting, validate_settings
from ssapling.train import derive_seed

__all__ = [
    "Configuration",
    "Design",
    "Group",
    "Named",
    "Run",
    "Seeds",
    "load_design",
    "run_key",
]

_SOURCE = re.compile(r"[a-z][a-z0-9_]*")  # never a hyphen, as SSAPling's own seed names have


@dataclass(frozen=True)
class Run:
    """One run of a configuration, as the design plans it.

    Attributes:
        configuration: Each factor's level, by the factor's name.
        run: The run index, from 1 to N_max.
        wave: The wave holding the run, from 1, in the design's order.
        seed: The run's root seed: its run index, or first_seed + run - 1 in a design that
            declares a first seed; the named sub-seeds come from it.
        name: Its configuration file's name without the suffix, such as `main`; None in a
            design without configuration files.
        learning_rate: Its configuration file's learning rate; None in a design without
            configuration files.
    """

    configuration: dict[str, str]
    run: int
    wave: int
    seed: int
    name: str | None = None
    learning_rate: float | None = None


@dataclass(frozen=True)
class Seeds:
    """A design's named sub-seeds: what is seeded, and what is listed beside it."""

    sources: list[str] = setting(
        min_length=1,
        description="The sources of randomness, each seeded on its own: lowercase letters, "
        "digits and underscores, starting with a letter.",
    )
    uncontrolled: list[str] = setting(
        default_factory=list, description="Sources nothing seeds, such as hardware, listed."
    )
    fixed: list[str] = setting(
        default_factory=list, description="What every run holds fixed, listed."
    )

    def validate(self) -> None:
        repeated = sorted({s for s in self.sources if self.sources.count(s) > 1})
        problems = [f"source {s!r} is repeated" for s in repeated]
        problems += [
            f"source {s!r} is not lowercase letters, digits and underscores, starting with a letter"
            for s in self.sources
            if not _SOURCE.fullmatch(s)
        ]
        if problems:
            raise ValueError("; ".join(problems))


@dataclass(frozen=True)
class Group:
    """Some of a design's configurations: a crossing of some levels, with its own runs."""

    runs: int = setting(ge=1, description="Its configurations have runs 1 to this.")
    factors: dict[str, list[str]] = setting(
        default_factory=dict,
        description="Levels for some of the design's factors; a factor not named takes every "
        "level.",
    )
    name: str | None = setting(
        None, description="Its configuration file's name, without the suffix; None: no file."
    )
    learning_rate: float | None = setting(
        None, gt=0, description="Its configuration file's learning rate; None: no file."
    )


@dataclass(frozen=True)
class Configuration:
    """A configuration file: one configuration of the paper, on any operation."""

    name: str = setting(min_length=1, description="Its name in the paper.")
    factors: dict[str, str] = setting(
        min_length=1,
        description="Its factor identifiers: each factor's level but the operation's, as stored.",
    )
    learning_rate: float = setting(gt=0, description="Its learning rate.")


@dataclass(frozen=True)
class Named:
    """An entry of a design's `configurations`: a configuration file, its operations and runs."""

    file: str = setting(min_length=1, description="The configuration file.")
    operations: list[str] = setting(min_length=1, description="The operations it runs on.")
    runs: int = setting(ge=1, description="Its runs on each operation: 1 to this.")


@dataclass(frozen=True)
class Design:
    """A design file's contents, checked."""

    factors: dict[str, list[str]] = setting(
        min_length=1,
        description="Each factor's levels, in order; every combination is one configuration, "
        "the first factor slowest.",
    )
    runs: int = setting(ge=1, description="N_max: every configuration has runs 1 to N_max.")
    waves: list[tuple[int, int]] = setting(
        min_length=1,
        description="Each wave's first and last run, in order, from run 1 to N_max with no gap "
        "or overlap.",
    )
    continuation: str = setting(min_length=1, description="The continuation rule, as text.")
    seeds: Seeds | None = setting(
        None, description="The named sub-seeds; without them, a run has only its root seed."
    )
    groups: list[Group] | None = setting(
        None,
        min_length=1,
        description="The configurations, as groups in order; None: the full crossing, with "
        "N_max runs.",
    )
    first_seed: int = setting(
        1, ge=1, description="Run 1's root seed; run k uses first_seed + k - 1."
    )

    def validate(self) -> None:
        problems = [
            message
            for name, levels in self.factors.items()
            for message in _level_problems(name, levels)
        ]
        for number, group in enumerate(self.groups or [], start=1):
            problems += _group_problems(number, group, self.factors, self.runs)
        expected = 1  # the run the next wave must start at
        for number, (first, last) in enumerate(self.waves, start=1):
            if first != expected:
                problems.append(f"wave {number} starts at run {first}, not {expected}")
            if last < first:
                problems.append(f"wave {number} ends at run {last}, before it starts")
            expected = last + 1
        if expected - 1 != self.runs:
            problems.append(f"the waves end at run {expected - 1}, not at N_max {self.runs}")
        if not problems:
            problems += _shared(self._crossings())
        if problems:
            raise ValueError("; ".join(problems))

    def configurations(self) -> list[dict[str, str]]:
        """Every configuration: each group's combinations of levels, in group order, the first
        factor slowest; without groups, every combination of the factors' levels."""
        return [configuration for configuration, _, _ in self._crossings()]

    def all_runs(self) -> list[Run]:
        """Every run, wave by wave; within a wave, configuration by configuration, then run by
        run, up to the configuration's runs; each with its group's name and learning rate
        (module docstring)."""
        groups = self.groups if self.groups is not None else [Group(runs=self.runs)]
        return [
            Run(
                configuration,
                run=run,
                wave=wave,
                seed=self.first_seed + run - 1,
                name=groups[number - 1].name,
                learning_rate=groups[number - 1].learning_rate,
            )
            for wave, (first, last) in enumerate(self.waves, start=1)
            for configuration, runs, number in self._crossings()
            for run in range(first, min(last, runs) + 1)
        ]

    def _crossings(self) -> list[tuple[dict[str, str], int, int]]:
        """Each configuration, with its runs and its group's number (1 without groups)."""
        names = list(self.factors)
        groups = self.groups if self.groups is not None else [Group(runs=self.runs)]
        return [
            (dict(zip(names, levels, strict=True)), group.runs, number)
            for number, group in enumerate(groups, start=1)
            for levels in itertools.product(
                *(group.factors.get(name, self.factors[name]) for name in names)
            )
        ]

    def sub_seeds(self, planned: Run) -> dict[str, int]:
        """Each source's seed for `planned`, from its root seed and the source's name alone."""
        sources = self.seeds.sources if self.seeds is not None else []
        return {name: derive_seed(planned.seed, name) for name in sources}


def run_key(configuration: Mapping[str, str], run: int) -> str:
    """The key of a configuration's run (module docstring): the first 32 hex digits of the
    SHA-256 of `{"configuration": {...}, "run": n}` as JSON with sorted keys, so the order the
    factors are given in doesn't matter."""
    identity = {"configuration": dict(configuration), "run": run}
    text = json.dumps(identity, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def load_design(path: str | Path) -> Design:
    """The design in the YAML or JSON file at `path`; its `configurations`, when it has them,
    as groups read from their configuration files (module docstring), each file's path
    relative to where the command runs, as every path in the settings is.

    Raises:
        ConfigError: The design, an entry of its `configurations` or a configuration file is
            malformed; it names every problem.
    """
    given = dict(load_config(path))
    if "configurations" in given and "groups" not in given:
        given["groups"] = [_group(entry) for entry in given.pop("configurations")]
    return validate_settings(Design, given)


def _group(entry: Mapping[str, object]) -> dict[str, object]:
    """The group an entry of a design's `configurations` stands for (module docstring)."""
    named = validate_settings(Named, entry)
    file = validate_settings(Configuration, load_config(named.file))
    return {
        "factors": {
            "operation": list(named.operations),
            **{name: [level] for name, level in file.factors.items()},
        },
        "runs": named.runs,
        "name": Path(named.file).stem,
        "learning_rate": file.learning_rate,
    }


def _level_problems(name: str, levels: list[str]) -> list[str]:
    if not levels:
        return [f"factor {name!r} has no levels"]
    repeated = sorted({level for level in levels if levels.count(level) > 1})
    return [f"factor {name!r} repeats level {level!r}" for level in repeated]


def _group_problems(
    number: int, group: Group, factors: dict[str, list[str]], runs: int
) -> list[str]:
    """What is wrong with group `number` (from 1) of a design with these factors and N_max."""
    problems = [f"group {number} names no factor {name!r}" for name in group.factors
                if name not in factors]  # fmt: skip
    for name, levels in group.factors.items():
        if name not in factors:
            continue
        found = _level_problems(name, levels)
        found += [f"factor {name!r} has no level {level!r}" for level in levels
                  if level not in factors[name]]  # fmt: skip
        problems += [f"group {number}: {problem}" for problem in found]
    if group.runs > runs:
        problems.append(f"group {number} has runs 1 to {group.runs}, past N_max {runs}")
    return problems


def _shared(crossings: list[tuple[dict[str, str], int, int]]) -> list[str]:
    """Each configuration in two groups, naming the groups."""
    groups: dict[str, list[int]] = {}
    for configuration, _, number in crossings:
        groups.setdefault(repr(configuration), []).append(number)
    return [
        f"configuration {configuration} is in groups {' and '.join(map(str, numbers))}"
        for configuration, numbers in groups.items()
        if len(numbers) > 1
    ]
