"""The collection access log: how a holdout opened for anything but its purpose is caught.

Every load and `get` of a collection writes one line: which collection, from which store, for
what purpose, under whose label. The log only appends, so reopening it never loses an entry.
`disallowed` gives the openings a role had no business making: any collection outside the
role's list, and any holdout collection opened for anything but the holdout's purpose.
"""

import json
from collections.abc import Collection, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from .membership import is_holdout

__all__ = ["Access", "AccessLog", "disallowed"]


@dataclass(frozen=True)
class Access:
    """One opening of a collection."""

    collection: str
    store: str  # "<part>/<task>": "baseline/<task>", "holdout-1/<task>", "holdout-2/<task>"
    purpose: str | None
    label: str  # who opened it: a run, a stage, the search


class AccessLog:
    """An append-only file of openings, one JSON line each."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def opened(self, collection: str, *, store: str, purpose: str | None, label: str) -> None:
        """Record one opening."""
        line = json.dumps(asdict(Access(collection, store, purpose, label)))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("ab") as file:
            file.write(line.encode("utf-8") + b"\n")

    def entries(self) -> list[Access]:
        """Every opening, in the order they were made."""
        if not self.path.exists():
            return []
        text = self.path.read_text(encoding="utf-8")
        return [Access(**json.loads(line)) for line in text.splitlines() if line]


def disallowed(
    entries: Iterable[Access], *, allowed: Collection[str], holdout_purpose: str
) -> list[Access]:
    """The openings outside `allowed`, or of a holdout's store for another purpose."""
    return [
        e
        for e in entries
        if e.collection not in allowed
        or (is_holdout(e.store.split("/")[0]) and e.purpose != holdout_purpose)
    ]
