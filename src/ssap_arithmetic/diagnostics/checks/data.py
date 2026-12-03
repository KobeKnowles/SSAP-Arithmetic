"""The data checks.

- **`collection-access`**: did a role open only its own collections, and a holdout's only for its
  purpose (testing on the holdout)? Its subject is an access log and the role's list.
- **`protected-sources`**: does training ever draw a held-out source? It makes draws 0 to N - 1
  of a stream again from the stream's seed and mix, and tests each against the membership
  itself, never through the stream's rejection. The membership is the run's part's (its round's
  draw, `baseline` unless the settings name another) and the first holdout's.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ssapling.core import load_config, load_named, setting

from ssap_arithmetic.data.access import Access, AccessLog, disallowed
from ssap_arithmetic.data.membership import Reserved, reserved
from ssap_arithmetic.data.stream import Mix, TrainingStream
from ssap_arithmetic.tasks import load_task

from ..registry import REGISTRY
from ..reports import Report, Table


@dataclass(frozen=True)
class AccessSettings:
    """Whose openings to check, against what."""

    log: str = setting(description="The access log, a JSON-lines file.")
    allowed: list[str] = setting(description="The collections the role may open.")
    holdout_purpose: str = setting(
        description="The one purpose that may open a holdout's collection."
    )


@dataclass(frozen=True)
class AccessSubject:
    """A role's openings and what it may open."""

    entries: tuple[Access, ...]
    allowed: frozenset[str]
    holdout_purpose: str


@REGISTRY.subject("collection-access", settings=AccessSettings)
def collection_access_subject(config: AccessSettings) -> AccessSubject:
    """The openings in the log, with the role's list."""
    entries = tuple(AccessLog(Path(config.log)).entries())
    return AccessSubject(entries, frozenset(config.allowed), config.holdout_purpose)


@REGISTRY.check("collection-access", subject="collection-access")
def collection_access(subject: AccessSubject) -> Report:
    """Did the role open only its own collections, and a holdout's only for its purpose?"""
    wrong = disallowed(
        subject.entries, allowed=subject.allowed, holdout_purpose=subject.holdout_purpose
    )
    if not wrong:
        return Report.ok(f"All {len(subject.entries)} openings were allowed.")
    rows = tuple((e.collection, e.store, e.purpose or "-", e.label) for e in wrong)
    names = ", ".join(sorted({e.collection for e in wrong}))
    return Report.problem(
        f"{len(wrong)} openings weren't allowed: {names}.",
        [Table(("collection", "store", "purpose", "label"), rows)],
    )


@dataclass(frozen=True)
class SourcesSettings:
    """Which stream to check, against which membership. The bands come from a specification,
    through the function `bands` names, found by name as tasks are: diagnostics never import the
    study code."""

    specification: str = setting(description="The collection specification the bands come from.")
    bands: str = setting(
        description="MODULE:NAME of the function giving the bands: (spec, operation, task) -> "
        "{name: Band}, such as ssap_arithmetic.study.sets.expand:training_bands."
    )
    root: str = setting(description="The collections directory, holding both reserved.txt files.")
    task: str = setting(description="The task's name in the specification, such as addition.")
    seed: int = setting(description="The stream's seed.")
    draws: int = setting(ge=1, description="How many draws, from 0, to make again and test.")
    mix: list[dict[str, Any]] = setting(description="The mix, as [{band: name, weight: w}, ...].")
    part: str = setting(
        "baseline",
        min_length=1,
        description="The run's part, its round's draw: its and holdout-1's membership are tested.",
    )


@dataclass(frozen=True)
class SourcesSubject:
    """A stream, its mix, how many draws to test, and the membership to test them against."""

    task: str
    stream: TrainingStream
    mix: Mix
    draws: int
    reserved: Reserved


@REGISTRY.subject("protected-sources", settings=SourcesSettings)
def held_out_sources_subject(config: SourcesSettings) -> SourcesSubject:
    """The stream the settings describe, and both parts' membership."""
    return build_sources(config, TrainingStream)


@REGISTRY.check("protected-sources", subject="protected-sources")
def held_out_sources(subject: SourcesSubject) -> Report:
    """Does any of the stream's draws hold a held-out source, in either order?"""
    hits = [
        (n, instance.id)
        for n in range(subject.draws)
        if (instance := subject.stream.draw(n, subject.mix)).problem_key in subject.reserved
    ]
    if not hits:
        return Report.ok(
            f"None of {subject.task}'s draws 0 to {subject.draws - 1} holds a reserved source."
        )
    return Report.problem(
        f"{len(hits)} of {subject.task}'s {subject.draws} draws hold a reserved source: draw "
        f"{hits[0][0]} first.",
        [Table(("draw", "problem"), tuple(hits))],
    )


def build_sources(config: SourcesSettings, stream: type[TrainingStream]) -> SourcesSubject:
    """The subject the settings describe, its stream made by `stream`."""
    spec = load_config(Path(config.specification))
    ((operation, where),) = (
        (op, w) for op, w in spec["operations"].items() if load_task(w).name == config.task
    )
    task = load_task(where)
    bands = load_named(config.bands, "bands function")(spec, operation, task)
    mix = tuple((bands[entry["band"]], float(entry["weight"])) for entry in config.mix)
    root = Path(config.root)
    held = reserved(root / config.part / "reserved.txt", root / "holdout-1" / "reserved.txt")
    return SourcesSubject(
        task.name, stream(task, reserved=held, seed=config.seed), mix, config.draws, held
    )
