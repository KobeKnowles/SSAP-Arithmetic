"""Reward policies.

A policy turns each step into a reward for the student, from the problem's named criteria
(tasks/criteria.py) and the world before and after the step. The teacher makes one `Rewards` per
episode, at reset (`ProceduralTeacher.rewards`); with no policy it makes none, so nothing is
rewarded. Reporting a reward is the answer to the teacher wrapper's `judge`, asked after each step
(environments/wrapper.py); the wrapper itself isn't in this repository, since no run of the
paper's uses it.

- `none`: 0.0.
- `outcome`: at the step that ends the episode, +1 if its end is correct, -1 if wrong or
  malformed, 0 if truncated (nothing was judged); 0 on every other step.
- `criteria`: +1 for each chosen criterion first met at this step; -1 if the step deviates in a
  chosen criterion's cells.
- `progress`: the change the step makes in `reached`.
- `custom`: a function named by MODULE:NAME, of the world before the step, its action, the world
  after and its end, as `Rewards.reward` takes them. The teacher loads it when it is built.

Every policy then adds `step_cost`, and `speaking_cost` when the step's action says something
aloud (a non-empty utterance); both are 0 unless set, and a cost is negative.

**Criteria** are chosen by name ("2 add") or by tag ("carry"), or `all`. Each is paid once, when
the running agreement first reaches it: a later match counts the earlier ones, so a world
that meets "2 add" pays "1 add" too, and a criterion broken and met again isn't paid again.

**A deviation in a criterion's cells** is judged on the world before the step, whose `reached` is
m: the step changes a cell of a chosen criterion and leaves it holding neither what checkpoint
m + 1, the next, leaves there, nor what the cell held once checkpoints 1 to m were met (their
required contents), or at the start if none of them writes it. So a wrong digit, a digit
written ahead of its checkpoint, and an erase of a met criterion's cell deviate; work toward the
next checkpoint, an undo back to what was there, and the procedure's own overwrites don't. A step
deviates at most once. Cells no chosen criterion has are never judged.

**Progress** is potential-based with `reached` as the potential, undiscounted: a step's reward is
reached(after) - reached(before), so a write and its erase sum to nothing, and the rewards of any
trajectory sum to how far its last world reaches beyond its first.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from ssapling.core import setting

from ssap_arithmetic.environments import EMPTY
from ssap_arithmetic.tasks.criteria import NamedCriterion, World, reached, required

OUTCOMES = {"correct": 1.0, "wrong": -1.0, "malformed": -1.0}
"""What `outcome` pays for each end; any other (truncated) pays 0."""

RewardFunction = Callable[[World, Mapping[str, Any], World, Mapping[str, Any] | None], float]
"""`custom`'s function: the world before a step, its action, the world after and its end report
(None unless the step ends the episode), giving the policy's term."""


@dataclass(frozen=True)
class RewardSettings:
    """A reward policy and the costs every step adds."""

    policy: Literal["none", "outcome", "criteria", "progress", "custom"] = setting(
        description=(
            "none: 0 everywhere. outcome: +1 or -1 at the step that ends the episode, as its end "
            "is correct or not (0 when truncated). criteria: +1 per chosen criterion when first "
            "met, -1 for a deviation in a chosen criterion's cells. progress: the change in "
            "reached. custom: the function `custom` names."
        )
    )
    criteria: tuple[str, ...] | Literal["all"] = setting(
        (),
        description=(
            "Under criteria, and only there: the criteria it pays for, each by its name (such as "
            "'2 add') or a tag (such as 'carry'), or all."
        ),
    )
    custom: str | None = setting(
        None,
        description=(
            "Under custom, and only there: its function, as MODULE:NAME, imported from the "
            "current directory, of the world before the step, its action, the world after and "
            "its end report (or None), giving the step's reward before the costs."
        ),
    )
    step_cost: float = setting(0.0, description="Added to every step's reward; a cost is negative.")
    speaking_cost: float = setting(
        0.0,
        description="Added to each step whose action says something aloud; a cost is negative.",
    )

    def validate(self) -> None:
        if self.policy == "criteria" and not self.criteria:
            raise ValueError(
                "policy criteria needs criteria: the names or tags it pays for, or all"
            )
        if self.policy != "criteria" and self.criteria:
            raise ValueError(f"criteria are named only under policy criteria, not {self.policy}")
        if (self.policy == "custom") != (self.custom is not None):
            raise ValueError(
                "custom: the function's MODULE:NAME, given exactly under policy custom"
            )


class Rewards:
    """One episode's rewards under a policy.

    Args:
        settings: The policy and its costs.
        criteria: The problem's named criteria, in order.
        start: The world at reset.
        custom: Under `custom`, its function, loaded from the settings' name.
    """

    def __init__(
        self,
        settings: RewardSettings,
        criteria: Sequence[NamedCriterion],
        start: World,
        custom: RewardFunction | None = None,
    ) -> None:
        self.settings = settings
        self._custom = custom
        self.criteria = tuple(criteria)
        self.start = dict(start)
        self._cells = [criterion.cells for criterion in self.criteria]
        self._required = required(self._cells)
        chosen = settings.criteria
        self._chosen = [
            chosen == "all"
            or criterion.name in chosen
            or not set(criterion.tags).isdisjoint(chosen)
            for criterion in self.criteria
        ]
        self._judged = {
            (x, y)
            for criterion, picked in zip(self.criteria, self._chosen, strict=True)
            if picked
            for x, y, _ in criterion.cells
        }  # the cells a deviation is judged in
        self._met = reached(self._cells, start)  # the running agreement

    def reward(
        self,
        before: World,
        action: Mapping[str, Any],
        after: World,
        end: Mapping[str, Any] | None,
    ) -> float:
        """The reward for a step taking `before` to `after` by `action`; `end` is the
        workspace's end report when the step ends the episode, else None."""
        policy = self.settings.policy
        term = 0.0
        if policy == "outcome":
            term = 0.0 if end is None else OUTCOMES.get(end["outcome"], 0.0)
        elif policy == "criteria":
            term = self._criteria(before, after)
        elif policy == "progress":
            term = self._progress(before, after)
        elif policy == "custom":
            assert self._custom is not None  # the teacher loads it under custom
            term = float(self._custom(before, action, after, end))
        term += self.settings.step_cost
        if action.get("utterance"):
            term += self.settings.speaking_cost
        return term

    def _progress(self, before: World, after: World) -> float:
        """The change the step makes in `reached`."""
        return float(reached(self._cells, after) - reached(self._cells, before))

    def _criteria(self, before: World, after: World) -> float:
        """+1 per chosen criterion the running agreement first reaches at this step, -1 if the
        step deviates in a chosen criterion's cells."""
        met = max(self._met, reached(self._cells, after))
        term = float(sum(self._chosen[self._met : met]))
        self._met = met
        if self._deviates(before, after):
            term -= 1.0
        return term

    def _deviates(self, before: World, after: World) -> bool:
        """Whether the step leaves a judged cell holding neither what the next checkpoint leaves
        there nor what it held once the met checkpoints were met (or at the start)."""
        m = reached(self._cells, before)
        holds = self._required[m - 1] if m else {}
        coming = {(x, y): symbol for x, y, symbol in self._cells[m]} if m < len(self._cells) else {}
        for cell in (set(before) | set(after)) & self._judged:
            new = after.get(cell, EMPTY)
            if new == before.get(cell, EMPTY):
                continue
            if cell in coming and new == coming[cell]:
                continue  # toward the next checkpoint
            if new != holds.get(cell, self.start.get(cell, EMPTY)):
                return True
        return False
