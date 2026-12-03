"""Copying files forward only. `collect` brings a collected run's later results through it, so
it decides what is added to a run's record and what is refused.

A run's output changes in two ways only: a file is added, or a file gets longer (SSAPling never
rewrites a document; a record and the access log are appended to). So a copy of it elsewhere is
brought up to date without ever replacing what that copy holds:

    files(folder)                 # every file under it, by relative path
    names, conflicts = pending(files(folder), to)
    bring(files(folder), to, names)

For each file, by what the destination `to` holds at the same relative path:

- nothing: it is **pending**, to be added;
- the start of the file: pending, to be replaced by the longer file;
- the same bytes, or more of them (an older copy arriving late): nothing to do;
- anything else: a **conflict**, since neither is the start of the other. The caller refuses.

`bring` writes each file beside its place (`<name>.tmp`), then renames it into it, so a file in
place is always whole; a copy that fails removes what it wrote beside. A `.tmp` a hard stop left
is never listed by `files`, and the next `bring` of that file writes over it.
"""

import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

__all__ = ["bring", "files", "pending"]

_BESIDE = ".tmp"


def files(folder: Path) -> dict[str, Path]:
    """Every file under `folder`, by its path relative to it (with `/`), sorted; none left
    beside by a stopped copy (`*.tmp`)."""
    folder = Path(folder)
    return {
        path.relative_to(folder).as_posix(): path
        for path in sorted(folder.rglob("*"))
        if path.is_file() and not path.name.endswith(_BESIDE)
    }


def pending(files: Mapping[str, Path], to: Path) -> tuple[list[str], list[str]]:
    """Of `files` (relative path: source file), the names `to` lacks or holds only the start
    of, and the names that conflict (module docstring). It writes nothing."""
    wanted, conflicts = [], []
    for name, source in files.items():
        place = Path(to) / name
        if not place.is_file():
            wanted.append(name)
            continue
        held, given = place.read_bytes(), Path(source).read_bytes()
        if given.startswith(held):
            if len(given) > len(held):
                wanted.append(name)
        elif not held.startswith(given):
            conflicts.append(name)
    return wanted, conflicts


def bring(files: Mapping[str, Path], to: Path, names: Sequence[str]) -> None:
    """Copy the files named `names` into `to`, at their relative paths: each beside its place,
    then renamed into it (module docstring).

    Raises:
        OSError: A copy failed; what it wrote beside is removed, and files brought before it
            stay.
    """
    for name in names:
        place = Path(to) / name
        place.parent.mkdir(parents=True, exist_ok=True)
        beside = place.with_name(place.name + _BESIDE)
        try:
            shutil.copyfile(files[name], beside)
            beside.replace(place)
        except BaseException:
            beside.unlink(missing_ok=True)
            raise
