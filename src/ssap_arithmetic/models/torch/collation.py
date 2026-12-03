"""Collation: training items to a batch of tensors, each step in its fixed slots.

A batch is B episodes by T steps, T the longest. Each step is laid out by `layout.lay_out`, the
function acting uses too; its utterance target fills the said slot (the target ends with EOS, then
PAD). Episodes shorter than T end with absent steps: never present, never supervised, their slots
all PAD and their arguments -1, so no loss and no mask ever counts them.
"""

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from ssapling.core import setting

from ssap_arithmetic.environments import EMPTY, PAD

from ..training_view import Item
from .layout import Layout, fill_slot, lay_out

__all__ = ["Steps", "StepsCollator", "StepsSettings", "collate"]


@dataclass
class Steps:
    """B episodes of T steps, as tensors.

    Attributes:
        cells: [B, T, H, W] long: each visible cell's symbol.
        arm: [B, T, H, W] float: 1 at the arm's cell.
        x, y: [H, W] float: each cell's offset from the body, in cells.
        heard: [B, T, L_u] long: the utterance heard, then PAD; None under U0.
        said: [B, T, L_u + 1] long: the utterance target (ending with EOS), then PAD; None under
            U0.
        action_type: [B, T] long: the target's type.
        argument: [B, T] long: the target's argument, or -1 where its type takes none.
        present: [B, T] bool: a real step, not padding.
        supervised: [B, T] bool: a step learned from.
        record_ids: Each episode's record.
        weight: [B, T] float: each step's loss weight, its item's; 1 at absent steps, which
            `present` alone keeps out of every loss. None, in a batch built by hand, means every
            weight is 1.
    """

    cells: torch.Tensor
    arm: torch.Tensor
    x: torch.Tensor
    y: torch.Tensor
    heard: torch.Tensor | None
    said: torch.Tensor | None
    action_type: torch.Tensor
    argument: torch.Tensor
    present: torch.Tensor
    supervised: torch.Tensor
    record_ids: tuple[str, ...]
    weight: torch.Tensor | None = None

    def to(self, device: torch.device | str) -> "Steps":
        """The same steps, on `device`."""
        moved: dict[str, Any] = {}
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            moved[field.name] = value.to(device) if isinstance(value, torch.Tensor) else value
        return Steps(**moved)


def collate(episodes: Sequence[Sequence[Item]], layout: Layout) -> Steps:
    """The steps of `episodes` (each a demonstration's training items, in order) as one batch.

    Raises:
        ValueError: An utterance heard is longer than L_u, or a target longer than L_u + 1; the
            error names the record and the step.
    """
    length = max(len(episode) for episode in episodes)
    spoken = layout.utterance_length is not None
    rows: list[dict[str, torch.Tensor]] = []
    for episode in episodes:
        for item in episode:
            rows.append(_step(layout, item))
        for _ in range(length - len(episode)):
            rows.append(_absent(layout))
    batch, steps = len(episodes), length

    def stacked(name: str) -> torch.Tensor:
        tensors = [row[name] for row in rows]
        return torch.stack(tensors).reshape(batch, steps, *tensors[0].shape)

    first = rows[0]
    return Steps(
        cells=stacked("cells"),
        arm=stacked("arm"),
        x=first["x"],
        y=first["y"],
        heard=stacked("heard") if spoken else None,
        said=stacked("said") if spoken else None,
        action_type=stacked("action_type"),
        argument=stacked("argument"),
        present=stacked("present"),
        supervised=stacked("supervised"),
        record_ids=tuple(episode[0].record_id for episode in episodes),
        weight=stacked("weight"),  # (B, T)
    )


def _step(layout: Layout, item: Item) -> dict[str, torch.Tensor]:
    where = f"record {item.record_id!r}, step {item.step}"
    try:
        row = lay_out(layout, item.observation, item.heard)
        if layout.utterance_length is not None:
            row["said"] = fill_slot(item.utterance or (), layout.utterance_length + 1, "said")
    except ValueError as error:
        raise ValueError(f"{where}: {error}") from None
    argument = item.action.argument
    row["action_type"] = torch.tensor(item.action.type)
    row["argument"] = torch.tensor(-1 if argument is None else argument)
    row["present"] = torch.tensor(True)
    row["supervised"] = torch.tensor(item.supervised)
    row["weight"] = torch.tensor(float(item.weight))  # ()
    return row


def _absent(layout: Layout) -> dict[str, torch.Tensor]:
    height, width = layout.height, layout.width
    row = {
        "cells": torch.full((height, width), EMPTY, dtype=torch.long),
        "arm": torch.zeros(height, width),
        "action_type": torch.tensor(0),
        "argument": torch.tensor(-1),
        "present": torch.tensor(False),
        "supervised": torch.tensor(False),
        "weight": torch.tensor(1.0),  # (): 1, so the weight is never a second mask
    }
    if layout.utterance_length is not None:
        row["heard"] = torch.full((layout.utterance_length,), PAD, dtype=torch.long)
        row["said"] = torch.full((layout.utterance_length + 1,), PAD, dtype=torch.long)
    return row


@dataclass(frozen=True)
class StepsSettings:
    """The layout a collator lays steps into."""

    fov: tuple[int, int] = setting(description="(h_x, h_y): the view's radii, as the workspace's.")
    max_utterance_length: int | None = setting(
        None, ge=1, description="L_u under U1; None under U0."
    )


class StepsCollator:
    """Collation as a component of SSAPling's collator registry: built with its layout's settings,
    then called with a list of episodes."""

    Settings = StepsSettings

    def __init__(self, config: StepsSettings) -> None:
        self.layout = Layout(tuple(config.fov), config.max_utterance_length)  # type: ignore[arg-type]

    def __call__(self, episodes: list[Sequence[Item]]) -> Steps:
        return collate(episodes, self.layout)
