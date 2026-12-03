"""The procedural teacher's settings.

Paper values live in the collection specifications (data/specifications/) and the teacher check
settings (configs/teachers/). The defaults here are the teacher's plainest form; the paper's
speaking levels are all four, with every action narrated, set there.
"""

from dataclasses import dataclass
from typing import Literal

from ssapling.core import setting

from .probes import ProbeSettings, PromptSettings
from .rewards import RewardSettings

LEVELS = ("plan", "semantic", "subgoal", "step")


@dataclass(frozen=True)
class TeacherSettings:
    """How a procedural teacher speaks, knows, moves and hands back."""

    levels: tuple[Literal["plan", "semantic", "subgoal", "step"], ...] = setting(
        ("plan", "semantic", "subgoal"),
        description="The levels that speak; the step level names each action as it is taken.",
    )
    knowledge: Literal["fixed", "focus"] = setting(
        "fixed",
        description=(
            "fixed: the teacher knows its view and what it read earlier in the same semantic "
            "step. focus: it knows only its focus, a rectangle in the view, and what it read "
            "earlier in the step; a look in view changes the focus and takes no step, and each "
            "step's about.focus says the change."
        ),
    )
    working: Literal["local"] = setting(
        "local",
        description="local: the body moves only to bring a target into view.",
    )
    hand_back: Literal["after_repair", "after_next_step"] = setting(
        "after_repair",
        description=(
            "When the teacher would return control after a repair: as soon as nothing is left to "
            "undo, or once the repaired semantic step is done."
        ),
    )
    off_problem: Literal["carry_on", "move_back"] = setting(
        "carry_on",
        description=(
            "What the teacher does when no cell the procedure owns is in view at the body: "
            "carry_on plans from where the body is, as anywhere else; move_back first moves the "
            "body back toward the nearest owned cell until it is in view, as a repair, so a "
            "student's move off the problem is a deviation. The paper's teacher moves back."
        ),
    )
    reward: RewardSettings | None = setting(
        None,
        description=(
            "The reward policy and its costs (teachers/rewards.py). Unset: no rewards at all; "
            "policy none pays 0.0 on every step."
        ),
    )
    probes: ProbeSettings | None = setting(
        None,
        description=(
            "The questions asked in let go about the facts the procedure declares, and how their "
            "answers are judged (teachers/probes.py). Their scores are rewards, so they "
            "need a reward policy. Unset: no probes."
        ),
    )
    prompts: PromptSettings | None = setting(
        None,
        description=(
            "The staged, delayed prompts said in guide while an error stands, and the thresholds "
            "they fade at (teachers/probes.py). Unset: no prompts."
        ),
    )

    def validate(self) -> None:
        if self.probes is not None and self.reward is None:
            raise ValueError(
                "probes: their scores are rewards, so they need a reward policy (reward; policy "
                "none pays only their scores)"
            )
