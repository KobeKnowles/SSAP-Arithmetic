"""Membership: which sources are held out, revealed only as yes or no.

A source key is stored as the sha256 of its canonical JSON: the membership files hold digests,
never problems. That guards against accidents (code reading a held-out problem), not against
someone determined: short problems could be recovered by hashing every candidate.

A part is a holdout when its name begins `holdout` (`is_holdout`): the first holdout's part,
`holdout-1`, and the second's, `holdout-2`. The rule reads the name alone, so the holdout's gate
can refuse before any file under the part is opened.

Training holds a `Reserved` and nothing else: it answers `key in reserved`, and has no length, no
iteration, no indexing and a repr that shows nothing. Both operand orders give the same answer,
since a source key sorts the operands.
"""

import hashlib
import json
from collections.abc import Hashable
from pathlib import Path

__all__ = ["Reserved", "digest", "is_holdout", "reserved"]


class Reserved:
    """The held-out sources, as digests: only `key in reserved`."""

    __slots__ = ("_digests",)

    def __init__(self, digests: frozenset[str]) -> None:
        self._digests = digests

    def __contains__(self, key: Hashable) -> bool:
        return digest(key) in self._digests

    def __repr__(self) -> str:
        return "Reserved(<membership only>)"


def reserved(*paths: Path) -> Reserved:
    """The sources reserved by the membership files at `paths`."""
    digests: set[str] = set()
    for path in paths:
        digests |= set(Path(path).read_text(encoding="utf-8").split())
    return Reserved(frozenset(digests))


def is_holdout(name: str) -> bool:
    """Whether the part `name` is a holdout: its name begins `holdout` (module docstring)."""
    return name.startswith("holdout")


def digest(key: Hashable) -> str:
    """The sha256 of the key's canonical JSON (a tuple is written as a list), without spaces."""
    return hashlib.sha256(json.dumps(key, separators=(",", ":")).encode("utf-8")).hexdigest()
