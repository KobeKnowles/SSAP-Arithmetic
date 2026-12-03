"""What a teacher wrapper's episode adds to the workspace's steps: the names of the operations it
asks a teacher and of the fields it adds to observations, and the helpers that make those fields,
which `records.replay` uses to rebuild a kept record and the training view to read a step's
answer (`answer_to`). The teacher wrapper itself, the workspace with a teacher inside it for
interactive training, isn't in this repository: no run of the paper's uses it.

**Channels**: fields the wrapper adds to each observation, after the workspace's, in a fixed
order, each off by default, so with none on the observation is the workspace's:
- `control` (`control_flag`): who controls the next step: `teacher`, `student`, or `none` after
  the last;
- `speaker`: who said the utterance the observation holds: `teacher` for the teacher's words in
  `demonstrate`, `self` for the student's and for the teacher's during a guide repair, so the
  field never shows who controls, and `none` when nothing was said, and at reset;
- `reward` (`reward_channel`): the step's reward, as its `rewards` report it, 0.0 when they
  report none, and at reset;
- `feedback`: the `feedback` contribution of the step's judgement, padded with PAD to L_u: all
  PAD when there is none, and at reset.
Only `control` looks ahead; the others describe the step just taken. U0 refuses `speaker` and
`feedback`. `observation_channels` makes them, here and when `replay` rebuilds a kept record.
The end rule and the end report are always the workspace's.

**MoveBody**: with `move_body: false` the wrapper refuses any MoveBody it would execute, the
teacher's answer included, and the reset and every step report it in `action_restrictions`
(`action_restrictions` makes them, here and in `replay`). The default keeps MoveBody.

**Teacher speech** (`teacher_speech`), off by default and refused under U0: after each step that
doesn't end the episode, once its judgement, its `next_step` answer and its intervention
decision are made, the wrapper asks its teacher `speak`, if it offers it, with the
problem's inputs, the mode, who controls the next step, the frame the step left and the
workspace's settings. An answered `speak` carries words for the student (its `speech`), which
replace the utterance the next observation holds, with speaker `teacher`; the student's own words
at that step are then not heard. The answer is recorded after the judgement in
`teacher_responses`. The procedural teacher speaks only its probes and prompts.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from ssapling.teachers import TeacherResponse

from .settings import WrapperSettings
from .symbols import PAD
from .workspace import AGENT

__all__ = [
    "CONTROL",
    "FEEDBACK",
    "JUDGE",
    "NEXT_STEP",
    "REWARD",
    "SPEAK",
    "SPEAKER",
    "SPEECH",
    "action_restrictions",
    "answer_to",
    "observation_channels",
    "speech_of",
    "with_speech",
]

NEXT_STEP = "next_step"
"""The operation the wrapper asks of its teacher: the next step, from the world as it is."""

JUDGE = "judge"
"""The operation the wrapper asks after each step, if its teacher offers it: the step's reward."""

CONTROL = "control"
"""The observation field naming who controls the next step, under `control_flag`."""

SPEAKER = "speaker"
"""The observation field naming who said the utterance the observation holds."""

REWARD = "reward"
"""The observation field holding the step's reward, under `reward_channel`."""

FEEDBACK = "feedback"
"""The observation field holding the teacher's feedback on the step; also its contribution kind
in a judgement (SSAPling's kind for feedback that is not a reward)."""

SPEAK = "speak"
"""The operation the wrapper asks after each step under `teacher_speech`, if its teacher offers
it: words the teacher says to the student."""

SPEECH = "speech"
"""The contribution kind of an answer to `speak`: the words, for the student, heard next."""


def observation_channels(
    settings: WrapperSettings,
    utterance_length: int | None,
    *,
    control: str,
    said: Mapping[str, Any] | None = None,
    by: str | None = None,
    rewards: Mapping[str, Any] | None = None,
    judgement: TeacherResponse | None = None,
    speech: str = "",
) -> dict[str, Any]:
    """The channels `settings` turn on, in their fixed order, for the observation after the
    step that executed `said`, `by` its controller, or at reset (`said` None).

    `control` is who controls the next step. The speaker is `teacher` for what the teacher said
    in demonstrate, and for its `speech` to the student, which the observation holds instead of
    what was said; `self` for anything else said; and `none` when nothing was said. The reward
    is the student's in the step's `rewards`, 0.0 when they are None. The
    feedback is the `feedback` contribution of the step's answered `judgement`, padded with PAD
    to `utterance_length`, L_u. The wrapper uses this as it runs, and `replay` to rebuild a kept
    record's observations.

    Raises:
        ValueError: The feedback isn't ASCII text, or is longer than L_u.
    """
    fields: dict[str, Any] = {}
    if settings.control_flag:
        fields[CONTROL] = control
    if settings.speaker:
        utterance = "" if said is None else said.get("utterance", "")
        shown = settings.mode == "demonstrate" and by == "teacher"
        fields[SPEAKER] = (
            "teacher" if speech else "none" if not utterance else "teacher" if shown else "self"
        )
    if settings.reward_channel:
        fields[REWARD] = 0.0 if rewards is None else float(rewards[AGENT])
    if settings.feedback:
        assert utterance_length is not None  # the wrapper refuses feedback under U0
        fields[FEEDBACK] = _padded(_remark(judgement), utterance_length)
    return fields


def action_restrictions(settings: WrapperSettings) -> Mapping[str, Any] | None:
    """What the wrapper refuses, beside the workspace's own rules: under `move_body: false`,
    `{"student": {"refused": ("move_body",)}}`; otherwise None. The wrapper reports it at reset
    and every step, and `replay` derives it again."""
    return None if settings.move_body else {AGENT: {"refused": ("move_body",)}}


def _remark(judgement: TeacherResponse | None) -> Any:
    """The answered `judgement`'s feedback for the student, or "" when there is none."""
    if judgement is None or judgement.status != "answered":
        return ""
    return judgement.contributions.get(FEEDBACK, {}).get(AGENT, "")


def _padded(text: Any, length: int, what: str = "feedback") -> bytes:
    """`text`, the teacher's `what`, as ASCII bytes, padded with PAD to `length`."""
    if not isinstance(text, str) or not text.isascii() or len(text) > length:
        raise ValueError(
            f"the teacher's {what} {text!r} is not ASCII text of at most L_u = {length} characters"
        )
    return text.encode("ascii") + bytes([PAD]) * (length - len(text))


def answer_to(responses: Sequence[TeacherResponse], operation: str) -> TeacherResponse | None:
    """A step's response to the wrapper's request for `operation` (`next_step`, `judge` or
    `speak`), found by the request's id, `<operation>:<step>`; None when it wasn't asked. A step
    records its responses in that order, each only when asked, so their places vary."""
    asked = f"{operation}:"
    return next((answer for answer in responses if answer.request_id.startswith(asked)), None)


def speech_of(answer: TeacherResponse | None) -> str:
    """The words of an answered `speak` for the student, or "" when there are none."""
    if answer is None or answer.status != "answered":
        return ""
    words: str = answer.contributions.get(SPEECH, {}).get(AGENT, "")
    return words


def with_speech(observations: Mapping[str, Any], speech: str, length: int) -> dict[str, Any]:
    """`observations` with the teacher's `speech` in place of the utterance they hold, padded with
    PAD to `length`, L_u. The wrapper hears it so as it runs, and `replay` again.

    Raises:
        ValueError: The speech isn't ASCII text, or is longer than L_u.
    """
    heard = _padded(speech, length, "speech")
    return {agent: {**seen, "utterance": heard} for agent, seen in observations.items()}
