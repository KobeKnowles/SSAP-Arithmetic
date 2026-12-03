"""The training view: a record turned into what a model learns from.

For each step of a record, one item: the observation the student had before the step, the
utterance it heard then, the action target and the utterance target in the model's own terms
(the vocabulary's), whether the step is supervised, and the labels asked for by name. It is the
one place training targets are decided. It takes two kinds of record:
- a demonstration, where the teacher acted at every step: each target is the action taken, and
  every step is supervised;
- a wrapper record (its reset's info names the wrapper): each target is the teacher's answer for
  the state the step was taken from, whoever acted, so the student's own wrong action is never a
  target. A step whose answer gave no target is unsupervised, and holds the executed action in
  its target fields, as context only.

Its settings (`TrainingViewSettings`) choose which steps are left unsupervised (`exclude`: the
deviating steps, and the teacher's steps after a deviation), what each item hears
(`utterance_conditioning`: what was heard, or the teacher's target utterance for the step
before), whether the teacher's words heard in show are given as the student's own (`relabel`),
and which labels each item carries, from the one registry, `LABELS`. The paper's runs train
with the defaults.

A silent step's utterance target is EOS alone, so a model learns when to say nothing.

`own_decisions` is the label of a model's own episode: its decisions as targets, forced ones
never. It is in `LABELS` too, read a step at a time, so there is one registry.
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from ssapling.core import setting, validate_settings
from ssapling.data import Record, RecordStep

from ssap_arithmetic.environments import AGENT, PAD
from ssap_arithmetic.environments.wrapper import NEXT_STEP, answer_to

from .interface import Kind, read_report
from .vocabulary import (
    ACTION_TYPES,
    ActionTarget,
    action_target,
    utterance_target,
    utterance_tokens,
)

__all__ = [
    "LABELS",
    "Item",
    "Source",
    "TrainingViewSettings",
    "own_decisions",
    "supervised_steps",
    "training_items",
    "workspace_steps",
]

_VIEWABLE = (None, "full", "full-without-utterances")  # live, full, and full replayed from actions
_SPEAKER = "speaker"  # the observation field naming who said the heard utterance


@dataclass(frozen=True)
class Item:
    """What a model learns from one step.

    Attributes:
        record_id: The record the step is from.
        step: The step's index, from 0.
        observation: What the student saw before the step: the view's cells, the arm, the x and
            y channels, and any channel the wrapper adds; the utterance it heard is `heard`.
        heard: Under U1, the utterance heard before the step, as tokens without PAD (under
            `utterance_conditioning: teacher`, the teacher's target utterance for the step
            before); under U0, None.
        action: The action target. On an unsupervised step with no teacher answer, the action
            executed, as context only.
        utterance: Under U1, the utterance target: the step's utterance and EOS, or EOS alone
            for a silent step; under U0, None.
        supervised: Whether the step is learned from.
        weight: The step's loss weight, at least 0: 1 unless whoever builds a batch's items
            gives another.
        labels: The labels asked for, by name (`LABELS`).
    """

    record_id: str
    step: int
    observation: Mapping[str, Any]
    heard: tuple[int, ...] | None
    action: ActionTarget
    utterance: tuple[int, ...] | None
    supervised: bool
    weight: float = 1.0
    labels: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Source:
    """What a label reads of one step.

    Attributes:
        step: The record's own step.
        control: Who produced the executed action: `teacher` or `student`.
        deviation: Whether the step was a deviation by the wrapper's rule; never in a
            demonstration.
        target: The teacher's target for the step, its action with its utterance; None when
            its answer gave none.
        about: What the target serves, the teacher's `about`; None with no target.
        speaker: Who said what the item hears: `teacher` (in show), `self` or `none`.
        relabelled: Whether `relabel` gave the teacher's words as the student's own.
    """

    step: RecordStep
    control: str
    deviation: bool
    target: Mapping[str, Any] | None
    about: Mapping[str, Any] | None
    speaker: str
    relabelled: bool


def _controller(source: Source) -> str:
    """Who produced the executed action: the step's control; the teacher in a demonstration."""
    return source.control


def _would_intervene(source: Source) -> bool | None:
    """Whether the step's target repairs the world (its `about.repairing`): the teacher would
    step in here."""
    return None if source.about is None else bool(source.about.get("repairing"))


def _error_at_step(source: Source) -> bool:
    """Whether the step deviated, by the wrapper's rule."""
    return source.deviation


def _decision(source: Source) -> str | None:
    """The target's kind: `think` for a NoOp that says something, `wait` for a silent NoOp,
    `act` for any other action."""
    if source.target is None:
        return None
    if source.target["type"] != "noop":
        return "act"
    return "think" if source.target.get("utterance") else "wait"


def _focus(source: Source) -> Any:
    """The target's focus change, `about.focus`: (left, top, right, bottom) in view cells, or
    None when the step changes no focus or the teacher keeps none."""
    return None if source.about is None else source.about.get("focus")


def _speaker(source: Source) -> str:
    """Who said what the item hears."""
    return source.speaker


def _relabelled(source: Source) -> bool:
    """Whether `relabel` made the teacher's words the student's own."""
    return source.relabelled


def _outcome(source: Source) -> bool | None:
    """On a student-controlled step with a target, whether it was correct: it didn't deviate;
    None on any other step."""
    if source.target is None or source.control != "student":
        return None
    return not source.deviation


def _own_decisions(source: Source) -> tuple[Kind | None, ...]:
    """The decisions the step's own model reported, as targets: an unforced one's kind, a forced
    one's None (`own_decisions` below, for a whole record)."""
    try:
        return _decision_targets(source.step)
    except ValueError as error:
        raise ValueError(f"step {source.step.index}: {error}") from None


def _decision_targets(step: RecordStep) -> tuple[Kind | None, ...]:
    """The decisions `step`'s report lists, in order, as targets: forced ones None.

    Raises:
        ValueError: The report breaks the interface's form.
    """
    decisions = read_report(step.diagnostics.get(AGENT))
    return tuple(None if decision.forced else decision.kind for decision in decisions)


LABELS: Mapping[str, Callable[[Source], Any]] = {
    "controller": _controller,
    "would_intervene": _would_intervene,
    "error_at_step": _error_at_step,
    "decision": _decision,
    "focus": _focus,
    "speaker": _speaker,
    "relabelled": _relabelled,
    "outcome": _outcome,
    "own_decisions": _own_decisions,
}
"""The one label registry: each label's name, and how it is read from a step."""


@dataclass(frozen=True)
class TrainingViewSettings:
    """How a record is viewed for training. The paper's runs train with the defaults."""

    exclude: tuple[Literal["deviation_state", "repairs"], ...] = setting(
        (),
        description=(
            "Steps left unsupervised. deviation_state: each deviating step. repairs: each "
            "teacher-controlled step after a deviation."
        ),
    )
    utterance_conditioning: Literal["own", "teacher"] = setting(
        "own",
        description=(
            "What each item hears, under U1. own: what was heard. teacher: the teacher's target "
            "utterance for the step before (what was heard when that step has no target)."
        ),
    )
    relabel: bool = setting(
        False,
        description=(
            "Whether the teacher's words heard in show are given as the student's own: speaker "
            "self, labelled relabelled."
        ),
    )
    labels: tuple[str, ...] = setting(
        (), description="The labels each item carries, by name (the registry, LABELS)."
    )

    def validate(self) -> None:
        unknown = [name for name in self.labels if name not in LABELS]
        if unknown:
            raise ValueError(f"labels: unknown {unknown}; the known labels are {', '.join(LABELS)}")


def training_items(
    record: Record, settings: TrainingViewSettings | Mapping[str, Any] | None = None
) -> list[Item]:
    """The items of `record`, a full (or live) demonstration or wrapper record: one per step,
    viewed by `settings` (`TrainingViewSettings`; the defaults when None).

    Raises:
        ConfigError: The settings are invalid, an unknown label among them.
        ValueError: The record can't be trained on, and the error says why: it was kept at
            actions, minimal or io (replay it with its task first); under U1, it was replayed
            from actions and has no utterances; it has teacher responses but names no wrapper;
            or a demonstration step was perturbed, so its action isn't the teacher's.
    """
    chosen = validate_settings(TrainingViewSettings, settings)
    header = record.header
    level = header.metadata.get("level")
    if level not in _VIEWABLE or header.reset is None:
        raise ValueError(
            f"record {header.id!r} is kept at {level!r}, with no observations to learn from: "
            "replay it with its task first"
        )
    environment = header.reset.info["environment"]
    spoken = environment.get("utterances") == "U1"
    if spoken and level == "full-without-utterances":
        raise ValueError(
            f"record {header.id!r} is under U1 but was replayed from an actions record, so it has "
            "no utterances to learn from"
        )
    view = tuple(environment["fov"])
    assert len(view) == 2  # the workspace's settings require (h_x, h_y)
    wrapper = header.reset.info.get("wrapper")
    show = wrapper is None or wrapper["mode"] == "demonstrate"
    seen = header.reset.observations[AGENT]
    items = []
    before: tuple[str, Mapping[str, Any] | None] | None = None  # the step before's control, target
    deviated = False  # whether any step so far deviated
    for step in record.steps:
        control, deviation, target, about = (
            _demonstrated(header.id, step) if wrapper is None else _answered(step)
        )
        # A full record's steps all completed.
        assert step.executed_actions is not None
        assert step.transition is not None
        observation = {key: value for key, value in seen.items() if key != "utterance"}
        heard = tuple(token for token in seen["utterance"] if token != PAD) if spoken else None
        if spoken and chosen.utterance_conditioning == "teacher" and before and before[1]:
            heard = utterance_tokens(before[1].get("utterance", ""))
        speaker = "none"
        if heard:
            speaker = "teacher" if show and before and before[0] == "teacher" else "self"
        relabelled = chosen.relabel and speaker == "teacher"
        if relabelled:
            speaker = "self"
        if chosen.relabel and observation.get(_SPEAKER) == "teacher":
            observation[_SPEAKER] = "self"
        excluded = ("deviation_state" in chosen.exclude and deviation) or (
            "repairs" in chosen.exclude and control == "teacher" and deviated
        )
        action = dict(target if target is not None else step.executed_actions[AGENT])
        said = action.pop("utterance", "")
        source = Source(step, control, deviation, target, about, speaker, relabelled)
        items.append(
            Item(
                record_id=header.id,
                step=step.index,
                observation=observation,
                heard=heard,
                action=action_target(action, (view[0], view[1])),
                utterance=utterance_target(said) if spoken else None,
                supervised=target is not None and not excluded,
                labels={name: LABELS[name](source) for name in chosen.labels},
            )
        )
        before, deviated = (control, target), deviated or deviation
        seen = step.transition.observations[AGENT]
    return items


def supervised_steps(items: Iterable[Item]) -> int:
    """How many of `items` are supervised: the steps learned from, for the cost ledger."""
    return sum(item.supervised for item in items)


_NOOP = ACTION_TYPES.index("noop")


def workspace_steps(items: Iterable[Item]) -> int:
    """How many of `items` are supervised and have a workspace action as their target, any type
    but NoOp: the supervised steps less the utterance-only ones, for the cost ledger. Under U0,
    which has no NoOp, every supervised step."""
    return sum(item.supervised and item.action.type != _NOOP for item in items)


def _demonstrated(
    record_id: str, step: RecordStep
) -> tuple[str, bool, Mapping[str, Any], Mapping[str, Any]]:
    """A demonstration step's control, deviation, target and about: the teacher's, with its
    action taken as the target."""
    if step.teacher_responses:
        raise ValueError(
            f"record {record_id!r} has teacher responses but its reset names no wrapper: a "
            "wrapper record's reset info holds the wrapper's settings"
        )
    about = step.diagnostics.get(AGENT)
    if not about:
        raise ValueError(
            f"record {record_id!r}: step {step.index} was perturbed (it has no teacher "
            "`about`), so its action isn't the teacher's; perturbed demonstrations are for "
            "checks, not training"
        )
    assert step.executed_actions is not None  # a full record's steps all completed
    return "teacher", False, step.executed_actions[AGENT], about


def _answered(
    step: RecordStep,
) -> tuple[str, bool, Mapping[str, Any] | None, Mapping[str, Any] | None]:
    """A wrapper step's control, deviation, target and about: its `next_step` answer's
    supervision for the student and its detail, when it was answered with one. The step's other
    responses (its judgement, the teacher's speech) are found by request id and never targets."""
    answer = answer_to(step.teacher_responses, NEXT_STEP)
    assert answer is not None  # the wrapper asks next_step for every state a step is taken from
    assert step.transition is not None  # a full record's steps all completed
    info = step.transition.info
    target = None
    if answer.status == "answered":
        target = answer.contributions.get("supervision", {}).get(AGENT)
    about = None
    if target is not None:
        about = answer.detail if isinstance(answer.detail, Mapping) else {}
    return info["control"], bool(info["deviation"]), target, about


def own_decisions(record: Record) -> list[tuple[Kind | None, ...]]:
    """The `own_decisions` label of `record`, an episode the student's model played: for each
    step, the decisions its step report lists, in order, as decision targets. An unforced
    decision's target is its kind. A forced one's is None: the decision limits made it, not the
    model, so it is never a target. A step whose model gave no report is one unforced act.
    Every step counts, teacher-controlled ones too; how much each target weighs is the loss's
    business.

    Raises:
        ValueError: A step's report breaks the interface's form; the error names the record and
            the step.
    """
    labels = []
    for step in record.steps:
        try:
            labels.append(_decision_targets(step))
        except ValueError as error:
            raise ValueError(f"record {record.header.id!r}, step {step.index}: {error}") from None
    return labels
