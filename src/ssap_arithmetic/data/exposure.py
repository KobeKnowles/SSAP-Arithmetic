"""The exposure record.

It counts each presentation of a tracked item by its id (the shortest problems', for retention),
and one total for everything else. Reversed operands are different items. Apart from them, it
counts each tracked item's replays (`replay`): episodes learned from again, which never change a
presentation count. Its state exports and restores exactly, so a run's checkpoints can hold it;
it lives in data/, not train/, because testing retention needs the presented subset and
evaluate/ may not import train/.
"""

from collections.abc import Iterable, Mapping
from typing import Any

from ssapling.tasks import Instance

__all__ = ["Exposure"]


class Exposure:
    """Presentations of the tracked items, by id, and how many others there were."""

    def __init__(self, tracked: Iterable[str]) -> None:
        self._tracked = frozenset(tracked)
        self._counts: dict[str, int] = {}
        self._others = 0
        self._replays: dict[str, int] = {}

    def present(self, instance: Instance) -> None:
        """Count one presentation."""
        if instance.id in self._tracked:
            self._counts[instance.id] = self._counts.get(instance.id, 0) + 1
        else:
            self._others += 1

    def replay(self, problem: str) -> None:
        """Count one replay of the problem with id `problem`, if it is tracked."""
        if problem in self._tracked:
            self._replays[problem] = self._replays.get(problem, 0) + 1

    def replays(self) -> dict[str, int]:
        """The tracked items replayed at least once, with their counts."""
        return dict(self._replays)

    def presented(self) -> dict[str, int]:
        """The tracked items presented at least once, with their counts: retention's subset."""
        return dict(self._counts)

    def others(self) -> int:
        """How many presentations were of untracked items."""
        return self._others

    def export_state(self) -> dict[str, Any]:
        """Its counts, as plain data; `replays` only once there is one, so a record that never
        replays (every run of the paper's) exports only its presentations."""
        state: dict[str, Any] = {"counts": dict(self._counts), "others": self._others}
        if self._replays:
            state["replays"] = dict(self._replays)
        return state

    def restore_state(self, state: Mapping[str, Any]) -> None:
        self._counts = dict(state["counts"])
        self._others = int(state["others"])
        self._replays = dict(state.get("replays", {}))
