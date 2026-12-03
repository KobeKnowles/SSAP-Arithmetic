"""The step layout: where each token of one step goes.

Under U1 a step is `OBS · cells (H·W) · UTT · heard (L_u) · BOS · said (L_u + 1) · ACT`; under U0,
`OBS · cells · ACT`: fixed slots, so every step has the same size. The part up to BOS (under U0,
up to the cells) is the step's **retained** part (`Layout.retained`); the said slot and ACT follow
it.

`lay_out` turns one step's observation and heard utterance into tensors, and both training
(through collation) and acting (through `lay_out_observation`) call it, so the two can't lay a step
out differently.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from ssap_arithmetic.environments import PAD

from ..vocabulary import cell

__all__ = ["Layout", "fill_slot", "lay_out", "lay_out_observation"]


@dataclass(frozen=True)
class Layout:
    """The slots of one step, for a view of radii `view` (h_x, h_y) and, under U1, utterances of
    up to `utterance_length` (L_u) characters; `utterance_length` is None under U0."""

    view: tuple[int, int]
    utterance_length: int | None

    @property
    def height(self) -> int:
        return 2 * self.view[1] + 1

    @property
    def width(self) -> int:
        return 2 * self.view[0] + 1

    @property
    def obs(self) -> int:
        return 0

    @property
    def cells(self) -> range:
        return range(1, 1 + self.height * self.width)

    @property
    def utt(self) -> int | None:
        return None if self.utterance_length is None else self.cells.stop

    @property
    def heard(self) -> range | None:
        if self.utterance_length is None:
            return None
        start = self.cells.stop + 1
        return range(start, start + self.utterance_length)

    @property
    def bos(self) -> int | None:
        return None if self.heard is None else self.heard.stop

    @property
    def said(self) -> range | None:
        if self.bos is None or self.utterance_length is None:
            return None
        return range(self.bos + 1, self.bos + 2 + self.utterance_length)

    @property
    def act(self) -> int:
        return self.cells.stop if self.said is None else self.said.stop

    @property
    def size(self) -> int:
        """Tokens per step."""
        return self.act + 1

    @property
    def retained(self) -> int:
        """Tokens of a step before the said slot and ACT."""
        return self.cells.stop if self.bos is None else self.bos + 1


def lay_out(
    layout: Layout, observation: Mapping[str, Any], heard: Sequence[int] | None
) -> dict[str, torch.Tensor]:
    """One step's inputs as tensors: the cells' symbols (H x W, long), the arm as a one-hot channel,
    each cell's x and y offset from the body (floats), and under U1 the heard slot (L_u, long:
    `heard`, then PAD).

    Raises:
        ValueError: Under U1, `heard` is longer than L_u.
    """
    height, width = layout.height, layout.width
    arm = torch.zeros(height * width)
    dx, dy = observation["arm"]
    arm[cell(dx, dy, layout.view)] = 1
    laid = {
        "cells": torch.tensor(list(observation["cells"]), dtype=torch.long).reshape(height, width),
        "arm": arm.reshape(height, width),
        "x": torch.tensor(observation["x"], dtype=torch.float32).reshape(height, width),
        "y": torch.tensor(observation["y"], dtype=torch.float32).reshape(height, width),
    }
    if layout.utterance_length is not None:
        laid["heard"] = fill_slot(heard or (), layout.utterance_length, "heard")
    return laid


def lay_out_observation(layout: Layout, observation: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """`lay_out` for the workspace's own observation, as a model acting receives it: its utterance
    field is the heard utterance, padded with PAD."""
    heard = None
    if layout.utterance_length is not None:
        heard = [token for token in observation["utterance"] if token != PAD]
    return lay_out(layout, observation, heard)


def fill_slot(tokens: Sequence[int], length: int, name: str) -> torch.Tensor:
    """A slot of `length` positions: `tokens`, then PAD.

    Raises:
        ValueError: `tokens` is longer than the slot; the error names the slot (`name`).
    """
    if len(tokens) > length:
        raise ValueError(
            f"the {name} utterance is {len(tokens)} tokens, longer than its slot of {length}"
        )
    return torch.tensor([*tokens, *[PAD] * (length - len(tokens))], dtype=torch.long)
