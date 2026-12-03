"""The cost ledger and the loss log.

Both are ledgers: they accumulate over the whole run, so a restore to a best checkpoint never
touches them. They export their state, so SSAPling's checkpoint stage saves them and a resumed run
continues them.

**The cost ledger** sums named cost streams per segment. A checkpoint taken now is `mark()`: it
ends the current segment and returns a mark. A restore to a mark is `restored(mark)`: it ends the
current segment and starts one that descends from the mark. So the segments form a tree, and the
current segment's line of descent is the training the selected agent descends from:

    segment 0 (6k) ─mark 0─▶ segment 1 (4k)          restored(0): segment 2 descends from 0
                        └──▶ segment 2 (5k) ...      selected path 0 + 2 = 11k; total 15k

- **total**: every segment, including the training discarded at restores;
- **selected path**: the current segment and each one it descends from;
- **overhead**: total - selected path, the cost of stopping and selection.

The ledger names no stream; the stages name theirs (`problems`, `steps`, ...).

**The loss log** keeps every update's losses by named term, with the ids of the records the
update learned from, and each record's own losses when the model gives them. SSAPling publishes
only the latest `learn` result.
"""

import copy
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = ["CostLedger", "LossLog"]


class CostLedger:
    """Named cost streams, per segment between checkpoints."""

    def __init__(self) -> None:
        # Each segment: the segment it descends from (None for the first) and its costs.
        self._segments: list[dict[str, Any]] = [{"parent": None, "costs": {}}]
        self._marks: list[int] = []  # the segments a mark ended

    def add(self, **costs: float) -> None:
        """Add `costs`, by stream, to the current segment."""
        current = self._segments[-1]["costs"]
        for stream, amount in costs.items():
            current[stream] = current.get(stream, 0) + amount

    def mark(self) -> int:
        """A checkpoint is taken now: end the segment, and return its mark."""
        mark = len(self._segments) - 1
        self._marks.append(mark)
        self._segments.append({"parent": mark, "costs": {}})
        return mark

    def restored(self, mark: int) -> None:
        """The run went back to the checkpoint at `mark`: what follows descends from it.

        Raises:
            ValueError: `mark` isn't a mark this ledger gave.
        """
        if mark not in self._marks:
            given = ", ".join(map(str, self._marks)) or "none"
            raise ValueError(f"mark {mark!r} is not one this ledger gave (its marks: {given})")
        self._segments.append({"parent": mark, "costs": {}})

    def costs(self) -> dict[str, dict[str, float]]:
        """Total, selected path and overhead, each by stream, for every stream ever added."""
        streams = list(dict.fromkeys(s for segment in self._segments for s in segment["costs"]))
        path: list[int] = []
        index: int | None = len(self._segments) - 1
        while index is not None:
            path.append(index)
            index = self._segments[index]["parent"]
        total = {stream: self._sum(stream, range(len(self._segments))) for stream in streams}
        selected = {stream: self._sum(stream, path) for stream in streams}
        return {
            "total": total,
            "selected_path": selected,
            "overhead": {stream: total[stream] - selected[stream] for stream in streams},
        }

    def export_state(self) -> dict[str, Any]:
        """The segments and marks, as plain data."""
        return {"segments": copy.deepcopy(self._segments), "marks": list(self._marks)}

    def restore_state(self, state: Mapping[str, Any]) -> None:
        """Return to what `export_state` saved."""
        self._segments = [
            {"parent": segment["parent"], "costs": dict(segment["costs"])}
            for segment in state["segments"]
        ]
        self._marks = list(state["marks"])

    def _sum(self, stream: str, segments: Sequence[int]) -> float:
        amounts: list[float] = [self._segments[i]["costs"].get(stream, 0) for i in segments]
        return sum(amounts)


class LossLog:
    """Every update's losses, with the records it learned from."""

    def __init__(self) -> None:
        self._entries: list[dict[str, Any]] = []

    def add(
        self,
        update: int,
        losses: Mapping[str, float],
        records: Sequence[str],
        per_record: Mapping[str, Sequence[float]] | None = None,
    ) -> None:
        """Log update number `update` (the run's `updates` counter): its losses by term, the
        records it learned from and, if the model gave them, each term's loss for each record, in
        `records`' order.

        Raises:
            ValueError: A term's per-record losses don't have one value per record; it names the
                term, and nothing is logged.
        """
        entry: dict[str, Any] = {"update": update, "losses": dict(losses), "records": list(records)}
        if per_record is not None:
            for term, values in per_record.items():
                if len(values) != len(records):
                    raise ValueError(
                        f"the per-record losses of {term!r} have {len(values)} values for "
                        f"{len(records)} records"
                    )
            entry["per_record"] = {term: list(values) for term, values in per_record.items()}
        self._entries.append(entry)

    def entries(self) -> list[dict[str, Any]]:
        """Every update logged, in order: update, losses, records and, if given, per_record."""
        return copy.deepcopy(self._entries)

    def of(self, record: str) -> list[dict[str, Any]]:
        """`record`'s own losses at each update that learned from it and gave per-record losses."""
        found = []
        for entry in self._entries:
            per_record = entry.get("per_record")
            if per_record is None:
                continue
            for position, learned in enumerate(entry["records"]):
                if learned == record:
                    losses = {term: values[position] for term, values in per_record.items()}
                    found.append({"update": entry["update"], "losses": losses})
        return found

    def export_state(self) -> dict[str, Any]:
        """The entries, as plain data."""
        return {"entries": copy.deepcopy(self._entries)}

    def restore_state(self, state: Mapping[str, Any]) -> None:
        """Return to what `export_state` saved."""
        self._entries = copy.deepcopy(list(state["entries"]))
