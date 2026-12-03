"""The observation builder: the one place observations are made.

Every value is immutable, so nothing in an observation can reach back into the world, and
SSAPling's default codec stores it as it is. Positions are offsets from the body: no absolute
position appears.
"""

from typing import Any

from .settings import WorkspaceSettings
from .store import CellStore
from .symbols import PAD
from .types import Position


class Observer:
    """Builds the student's observations for one set of workspace settings.

    Attributes:
        h_x, h_y: The view's radii.
        utterance_length: L_u under U1; None under U0, which has no utterance field.
        x, y: Each visible cell's offset from the body, in the order of `cells`. The same at
            every step.
        description: The declared fields, the view's shape (rows, columns) and L_u.
    """

    def __init__(self, settings: WorkspaceSettings) -> None:
        self.h_x, self.h_y = settings.fov
        self.utterance_length = settings.max_utterance_length
        rows = range(self.h_y, -self.h_y - 1, -1)  # from the top: y runs up
        columns = range(-self.h_x, self.h_x + 1)
        self.x = tuple(dx for _ in rows for dx in columns)
        self.y = tuple(dy for dy in rows for _ in columns)
        fields: tuple[str, ...] = ("cells", "arm", "x", "y")
        if self.utterance_length is not None:
            fields += ("utterance",)
        self.description: dict[str, Any] = {
            "fields": fields,
            "shape": (len(rows), len(columns)),
            "max_utterance_length": self.utterance_length,
        }

    def observe(
        self, world: CellStore, body: Position, arm: Position, utterance: str
    ) -> dict[str, Any]:
        """The observation of `world` from `body`, with the arm at `arm` and `utterance` heard."""
        observation: dict[str, Any] = {
            "cells": world.window(body[0], body[1], self.h_x, self.h_y),
            "arm": (arm[0] - body[0], arm[1] - body[1]),
            "x": self.x,
            "y": self.y,
        }
        if self.utterance_length is not None:
            padding = bytes([PAD]) * (self.utterance_length - len(utterance))
            observation["utterance"] = utterance.encode("ascii") + padding
        return observation
