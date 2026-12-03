"""Teacher demonstrations of any problems, made live in worker processes, and stored ones read
back.

Workers reuse SSAPling's `batches`: its collate hook runs in each worker, so there it makes a
chunk of problems' demonstrations, and applies `then` to each record, so a caller can turn records
into what it needs (such as training items) without sending them back whole. `data/` may not
import `models/`, so the caller passes `then`.

    for record in live(problems, task="...:Addition", condition=..., teacher=..., workers=3):
        ...

The problems are read only as far as the demonstrations are taken, so they may be an endless
stream, and the workers keep a few chunks ahead.

**Stored trajectories**: the teacher pass can keep what it makes (`teacher_pass(...,
keep=directory)`), one compressed record per item of a round's part, in `<directory>/<part>/
<task>/<condition>/`, a SSAPling `RecordStore(compress=True)`, with a `fingerprint` document: a
hash of the teacher's and the task's source files, the teacher settings and the condition.
`stored` reads them back only while all three still match, so a teacher change never leaves
stale trajectories in use. A holdout's trajectories are never stored. A held-out collection's are
read through its loaded collections (`Loaded.trajectories`), behind the same gate and log.
"""

import asyncio
import functools
import hashlib
import inspect
from collections.abc import Callable, Generator, Iterable, Mapping
from pathlib import Path
from typing import Any

import ssapling
from ssapling.data import Record, RecordStore, batches

from ssap_arithmetic.tasks import load_task
from ssap_arithmetic.teachers import demonstrate

__all__ = ["FINGERPRINT", "fingerprint", "fingerprint_files", "live", "stored"]

FINGERPRINT = "fingerprint"  # the stored set's document


def live(
    problems: Iterable[Mapping[str, Any]],
    *,
    task: str,
    condition: Mapping[str, Any],
    teacher: Mapping[str, Any],
    workers: int,
    chunk: int = 4,
    then: Callable[[Record], Any] | None = None,
) -> Generator[Any, None, None]:
    """Each problem's demonstration by `task`'s teacher under `condition` (workspace settings,
    step limit included), in order: the record, or `then` of it, made in `workers` worker processes
    (0: here), `chunk` problems at a time. With workers, `then` must be a module-level function.
    """
    make = functools.partial(
        _demonstrate_each, task=task, condition=dict(condition), teacher=dict(teacher), then=then
    )
    for made in batches(problems, make, batch_size=chunk, workers=workers):
        yield from made


def _demonstrate_each(
    problems: list[Mapping[str, Any]],
    *,
    task: str,
    condition: dict[str, Any],
    teacher: dict[str, Any],
    then: Callable[[Record], Any] | None,
) -> list[Any]:
    loaded = load_task(task)
    with asyncio.Runner() as runner:  # one event loop for the batch (teachers.demonstrate)
        records = [
            demonstrate(loaded, condition, teacher, inputs, record_id=_name(inputs), runner=runner)
            for inputs in problems
        ]
    return records if then is None else [then(record) for record in records]


def _name(inputs: Mapping[str, Any]) -> str:
    return " ".join(f"{key}={value}" for key, value in sorted(inputs.items()))


def stored(
    directory: Path,
    part: str,
    task_name: str,
    task: Any,
    condition_name: str,
    condition: Mapping[str, Any],
    teacher: Mapping[str, Any],
) -> Callable[[str], Record]:
    """A reader of the trajectories stored for one task and condition, by item id.

    Raises:
        ValueError: The stored set is stale: its fingerprint, teacher settings or condition
            differ from the current ones; the message says which.
    """
    store = RecordStore(Path(directory) / part / task_name / condition_name)
    recorded = store.load_document(FINGERPRINT)
    expected = record_of(task, condition, teacher)
    for key, what in (
        ("fingerprint", "the teacher's or the task's source has changed since"),
        ("teacher", "the teacher settings differ"),
        ("condition", "the condition differs"),
    ):
        if recorded[key] != expected[key]:
            raise ValueError(f"{store.root}: stale trajectories: {what} ({key})")
    return store.read


def record_of(
    task: Any, condition: Mapping[str, Any], teacher: Mapping[str, Any]
) -> dict[str, Any]:
    """What a stored set records about how it was made."""
    return {
        "fingerprint": fingerprint(task),
        "teacher": dict(teacher),
        "condition": dict(condition),
    }


def fingerprint(task: Any) -> str:
    """A hash of everything a demonstration's steps depend on: SSAPling's version and the
    contents of `fingerprint_files`."""
    root = Path(__file__).resolve().parents[1]  # ssap_arithmetic
    digest = hashlib.sha256(ssapling.__version__.encode())
    for path in fingerprint_files(task):
        digest.update(_relative(path, root).encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def fingerprint_files(task: Any) -> list[Path]:
    """The source files a demonstration's steps depend on, sorted: the teachers, environments and
    tasks packages; the task's own package, or for a bundle its whole family (`bundles/arithmetic`,
    since multiplication's procedure calls addition's `add`, and division's `add` and `sub`); and
    the files directly in the packages above that."""
    root = Path(__file__).resolve().parents[1]  # ssap_arithmetic
    files: set[Path] = set()
    for package in ("teachers", "environments", "tasks"):
        files |= {p for p in (root / package).rglob("*") if p.suffix in (".py", ".yaml")}
    leaf = Path(inspect.getfile(type(task))).resolve().parent
    family = next((p for p in (leaf, *leaf.parents) if p.parent == root / "bundles"), leaf)
    files |= {p for p in family.rglob("*") if p.suffix in (".py", ".yaml")}
    parent = family.parent
    while (parent / "__init__.py").exists() and parent != root:
        files |= {p for p in parent.iterdir() if p.is_file() and p.suffix in (".py", ".yaml")}
        parent = parent.parent
    return sorted(files)


def _relative(path: Path, root: Path) -> str:
    for base in (root.parent, Path.cwd()):
        if path.is_relative_to(base):
            return path.relative_to(base).as_posix()
    return path.name
