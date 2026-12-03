"""The workspace's settings, and the teacher wrapper's.

Paper values live in configs/ and data/specifications/, never here: the view and the step limit
have no defaults, and the other defaults are the environment's plainest form. The wrapper's mode
has no default.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from ssapling.core import setting

# The three forms a step limit takes; `plus` is optional where it appears.
_FORMS = ("steps", "per_size", "times_teacher_steps")


@dataclass(frozen=True)
class WorkspaceSettings:
    """How a workspace behaves: its view, step limit, utterances, NoOp and end rule."""

    fov: tuple[int, int] = setting(
        description="(h_x, h_y): the view is (2h_x+1) x (2h_y+1) cells, centred on the body."
    )
    step_limit: dict[str, int | float] = setting(
        description=(
            "The steps allowed: {steps: n}; {per_size: a, plus: b}, the ceiling of a x size + b; "
            "or {times_teacher_steps: k, plus: c}, the ceiling of k x T_teach + c. The numbers "
            "are read as exact decimals."
        )
    )
    utterances: Literal["U0", "U1"] = setting(
        "U0", description="U0: no utterance channel. U1: each step may carry an utterance."
    )
    max_utterance_length: int | None = setting(
        None, ge=1, description="L_u, the longest utterance: required under U1, refused under U0."
    )
    noop: bool = setting(False, description="Whether NoOp, an action that changes nothing, exists.")
    end: Literal["submit", "correct", "either"] = setting(
        "submit",
        description=(
            "submit: Submit ends the episode. correct: the first correct answer ends it, and there "
            "is no Submit. either: whichever comes first."
        ),
    )

    def validate(self) -> None:
        if min(self.fov) < 0:
            raise ValueError(f"fov: the radii are 0 or more, got {list(self.fov)}")
        if self.utterances == "U1" and self.max_utterance_length is None:
            raise ValueError("max_utterance_length: required under U1")
        if self.utterances == "U0" and self.max_utterance_length is not None:
            raise ValueError("max_utterance_length: U0 has no utterance channel, so it takes none")
        _check_step_limit(self.step_limit)


@dataclass(frozen=True)
class WrapperSettings:
    """How the teacher wrapper runs an episode: who controls each step, the channels it adds to
    each observation, all off by default, and whether MoveBody is available.

    The rule's setting is `intervention`, not `intervene`, which is SSAPling's episode setting.
    """

    mode: Literal["demonstrate", "interactive", "observe"] = setting(
        description=(
            "demonstrate: the teacher acts every step, and the student is still asked and its "
            "proposal recorded. interactive: the student acts, and the teacher takes control "
            "after a deviation, as `intervention` says. observe: the student acts every step, "
            "and the teacher's answers are recorded as targets, never executed."
        )
    )
    deviation: Literal["any_difference", "repair_needed"] = setting(
        "any_difference",
        description=(
            "Which student steps are deviations. any_difference: an action or utterance other "
            "than its target. repair_needed: a step after which the teacher must repair a world "
            "that needed no repair, or a wrong or malformed Submit."
        ),
    )
    intervention: (
        Literal["never", "immediately", "after_k_steps", "explain_then_wait", "custom"] | None
    ) = setting(
        None,
        description=(
            "When the teacher takes control to repair, in interactive mode, where it is required, "
            "and keeps it until it hands back. never: deviations are only recorded. immediately: "
            "right after a deviation. after_k_steps: after `wait` student steps, if still needed. "
            "explain_then_wait: it says what is wrong, then as after_k_steps. custom: the "
            "function `custom` names decides."
        ),
    )
    wait: int | None = setting(
        None,
        ge=0,
        description=(
            "k, the student's steps to recover before the teacher steps in: required by "
            "after_k_steps and explain_then_wait, refused by the other rules."
        ),
    )
    custom: str | None = setting(
        None,
        description=(
            "The custom rule, as MODULE:NAME: a function of the teacher's answer, the deviating "
            "step and its age, answering step_in or wait. Required by custom, refused otherwise."
        ),
    )
    control_flag: bool = setting(
        False, description="Whether each observation names who controls the next step."
    )
    speaker: bool = setting(
        False,
        description=(
            "Whether each observation names who said the utterance it holds: teacher (in "
            "demonstrate), self, or none. Refused under U0."
        ),
    )
    reward_channel: bool = setting(
        False,
        description="Whether each observation holds the last step's reward, 0.0 when none.",
    )
    feedback: bool = setting(
        False,
        description=(
            "Whether each observation holds the teacher's feedback on the last step, padded "
            "with PAD to L_u. Refused under U0."
        ),
    )
    move_body: bool = setting(
        True,
        description=(
            "Whether MoveBody is available. With false, the wrapper refuses it, the teacher's "
            "included, and its action restrictions say so."
        ),
    )
    teacher_speech: bool = setting(
        False,
        description=(
            "Whether the teacher speaks to the student (its probes and prompts): after each "
            "step its answer to speak, if any, replaces the utterance the next observation holds, "
            "with speaker teacher. Refused under U0."
        ),
    )

    def validate(self) -> None:
        if self.mode == "interactive" and self.intervention is None:
            raise ValueError("intervention: required under mode interactive")
        if self.mode != "interactive" and self.intervention is not None:
            raise ValueError(
                f"intervention: only mode interactive intervenes; {self.mode} takes none"
            )
        waiting = self.intervention in ("after_k_steps", "explain_then_wait")
        if waiting and self.wait is None:
            raise ValueError(f"wait: required by intervention {self.intervention}")
        if not waiting and self.wait is not None:
            raise ValueError(
                f"wait: only after_k_steps and explain_then_wait wait; {self.intervention} doesn't"
            )
        if (self.intervention == "custom") != (self.custom is not None):
            raise ValueError("custom: the rule's MODULE:NAME, given exactly under custom")


def _check_step_limit(step_limit: Mapping[str, int | float]) -> None:
    forms = [form for form in _FORMS if form in step_limit]
    allowed = {"steps"} if forms == ["steps"] else {*forms, "plus"}
    if len(forms) != 1 or not set(step_limit) <= allowed:
        raise ValueError(
            "step_limit: give one of {steps: n}, {per_size: a, plus: b} or "
            f"{{times_teacher_steps: k, plus: c}}; got {dict(step_limit)}"
        )
    (form,) = forms
    value = step_limit[form]
    if form == "steps" and (value != int(value) or value < 1):
        raise ValueError(f"step_limit: steps must be a whole number, 1 or more; got {value}")
    if form != "steps" and value <= 0:
        raise ValueError(f"step_limit: {form} must be more than 0; got {value}")
    if step_limit.get("plus", 0) < 0:
        raise ValueError(f"step_limit: plus must be 0 or more; got {step_limit['plus']}")
