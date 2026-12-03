"""Records at four levels: keeping, replaying, and rebuilding the world.

The workspace reports everything at every step, and SSAPling's loop records it all: that live
record is full. A level is chosen when a record is kept:

- `actions`: what the episode can't derive, without any utterance;
- `minimal`: the same, with the utterances;
- `io`: the problem going in and the result coming out, with no steps;
- `full`: everything.

Every level's summary holds the end: the rule, the outcome, the answer and the steps used. The
level is in the header's metadata, under "level". Replaying a minimal record gives exactly the
full record; replaying an actions record gives it without utterances.

A full record also rebuilds the world (`worlds`) and the frame (`frames`) after reset and after
every step.

**Wrapper records** are kept and replayed the same way. Every level keeps the wrapper's settings,
the reset's `wrapper`, and `actions` and `minimal` keep each step's wrapper fields (`control`,
`deviation`, `intervention`), its rewards and its teacher responses: what the wrapper decided,
which replay can't derive without the wrapper's teacher and rule. Replay runs the workspace, puts
them back, and rebuilds the wrapper's observation channels with the wrapper's own
`observation_channels`, finding each step's judgement and speech among its teacher responses by
request id. Where the teacher spoke to the student, its words are put back in place of the
utterance, as the wrapper's student heard them. From an actions record, observations have no
`speaker` or `feedback` either: without the utterances, replay can't say who spoke.
"""

import copy
import dataclasses
from collections.abc import Mapping
from typing import Any

from ssapling.core import validate_settings
from ssapling.data import Record, RecordStep
from ssapling.environments import ResetResult, StepResult

from .contracts import WorkspaceTask
from .settings import WrapperSettings
from .store import CellStore
from .types import Frame, Position
from .workspace import AGENT, WorkspaceEnvironment
from .wrapper import (
    CONTROL,
    FEEDBACK,
    JUDGE,
    SPEAK,
    SPEAKER,
    action_restrictions,
    answer_to,
    observation_channels,
    speech_of,
    with_speech,
)

LEVELS = ("actions", "minimal", "io", "full")

# What each level keeps of the reset's information.
_SETUP = ("environment", "task", "inputs")
_LAYOUT = (*_SETUP, "workspace", "fields", "answer_fields", "body", "arm", "budget")

# The level of a replayed actions record: full, but with no utterances anywhere.
_SILENT_FULL = "full-without-utterances"

# A wrapper record's settings, in its reset's information.
_WRAPPER = "wrapper"

# A wrapper record step's own information, kept at actions and minimal.
_WRAPPED = (CONTROL, "deviation", "intervention", "asked")

# The observation fields an actions record can't rebuild.
_SPOKEN = ("utterance", SPEAKER, FEEDBACK)


def keep(record: Record, level: str) -> Record:
    """`record`, a finished live or full record of the workspace, kept at `level`.

    Raises:
        ValueError: An unknown level, or a record that isn't a finished full one.
    """
    if level not in LEVELS:
        raise ValueError(f"the levels are {', '.join(LEVELS)}; got {level!r}")
    _require_full(record, "keep")
    last = record.steps[-1].transition if record.steps else None
    if record.summary is None or last is None or "end" not in last.info:
        raise ValueError(f"record {record.header.id!r} has not ended, so it can't be kept")
    end = last.info["end"]
    summary = dict(record.summary.metadata, end=end)
    if level in ("io", "full"):
        summary["final_workspace"] = worlds(record)[-1].cells()
    header = record.header
    assert header.reset is not None  # a full record has one: checked above
    metadata = dict(header.metadata, level=level)
    if level == "full":
        reset, steps = header.reset, record.steps
    elif level == "io":
        reset, steps = _reset_with(header.reset, _LAYOUT), ()
    else:
        reset = _reset_with(header.reset, _SETUP)
        steps = tuple(_thin(step, utterances=level == "minimal") for step in record.steps)
    return Record(
        header=dataclasses.replace(header, reset=reset, metadata=metadata),
        steps=steps,
        summary=dataclasses.replace(record.summary, metadata=summary),
    )


def replay(record: Record, task: WorkspaceTask) -> Record:
    """The full record, from an actions, minimal or full record and the task it was made with.

    From an actions record, no step carries an utterance and no observation has an utterance
    field: the record can't say what was heard, so nothing is put in its place. A wrapper
    record's steps get back the wrapper's fields, rewards and responses the record kept, and its
    observations the wrapper's channels and its action restrictions, rebuilt; from an actions
    record, without `speaker` and `feedback`.

    Raises:
        ValueError: An io record, which can't be replayed, or a task whose name or version
            differs from the record's.
    """
    header = record.header
    level = header.metadata.get("level")
    if (
        level not in ("actions", "minimal", "full")
        or header.reset is None
        or record.summary is None
    ):
        raise ValueError(f"only finished actions, minimal and full records replay; got {level!r}")
    made_with = header.reset.info["task"]
    if made_with != {"name": task.name, "version": task.version}:
        raise ValueError(
            f"record {header.id!r} was made with {made_with['name']} version "
            f"{made_with['version']}, not {task.name} version {task.version}"
        )
    env = WorkspaceEnvironment(header.reset.info["environment"], task)
    reset = env.reset(options=header.reset.info["inputs"])
    wrapper = header.reset.info.get(_WRAPPER)
    settings = None if wrapper is None else validate_settings(WrapperSettings, wrapper)
    length = env.settings.max_utterance_length
    if settings is not None:
        reset = dataclasses.replace(
            _channelled(
                reset, observation_channels(settings, length, control=_controller(record, 0))
            ),
            info={**reset.info, _WRAPPER: wrapper},
            action_restrictions=action_restrictions(settings),
        )
    silent = level == "actions"
    steps = []
    for index, step in enumerate(record.steps):
        executed = step.executed_actions or {}
        transition = env.step({AGENT: executed[AGENT]})
        proposals = {
            agent: step.proposals.get(agent, executed[agent])
            for agent in step.acting
            if agent in step.proposals or (agent in executed and not _defaulted(step, agent))
        }
        if settings is not None:
            kept = step.transition
            assert kept is not None  # a finished record's steps all completed
            speech = speech_of(answer_to(step.teacher_responses, SPEAK))
            fields = observation_channels(
                settings,
                length,
                control=_controller(record, index + 1),
                said=executed[AGENT],
                by=kept.info[CONTROL],
                rewards=kept.rewards,
                judgement=answer_to(step.teacher_responses, JUDGE),
                speech=speech,
            )
            if speech:  # the teacher's words were heard in place of the utterance
                assert length is not None  # the wrapper refuses teacher speech under U0
                heard = with_speech(transition.observations, speech, length)
                transition = dataclasses.replace(transition, observations=heard)
            transition = dataclasses.replace(
                _channelled(transition, fields),
                rewards=kept.rewards,
                info={**transition.info, **kept.info},
                executed_actions=step.executed_actions,
                teacher_responses=step.teacher_responses,
                action_restrictions=action_restrictions(settings),
            )
        if silent:
            transition = _without_utterances(transition)
        steps.append(dataclasses.replace(step, proposals=proposals, transition=transition))
    if silent:
        reset = _without_utterances(reset)
    summary = dict(record.summary.metadata, final_workspace=env.render().cells)
    metadata = dict(header.metadata, level=_SILENT_FULL if silent else "full")
    return Record(
        header=dataclasses.replace(header, reset=reset, metadata=metadata),
        steps=tuple(steps),
        summary=dataclasses.replace(record.summary, metadata=summary),
    )


def worlds(record: Record) -> list[CellStore]:
    """The world after reset and after each step, rebuilt from a live or full record.

    Raises:
        ValueError: A record at another level: replay an actions or minimal record first.
    """
    _require_full(record, "rebuild worlds from")
    assert record.header.reset is not None  # checked above
    world = CellStore()
    for x, y, symbol in record.header.reset.info["workspace"]:
        world.write(x, y, symbol)
    found = [copy.deepcopy(world)]
    for step in record.steps:
        assert step.transition is not None  # a full record's steps all completed
        for x, y, _old, new in step.transition.info["changed"]:
            world.write(x, y, new)
        found.append(copy.deepcopy(world))
    return found


def frames(record: Record) -> list[Frame]:
    """The frame after reset and after each step, rebuilt from a live or full record.

    Each equals what `render()` returned at that moment. An unfinished or failed record gives
    frames up to its last step. In a record replayed from actions, each frame's utterance is
    None: the record doesn't know what was heard.

    Raises:
        ValueError: A record at another level: replay an actions or minimal record first.
    """
    _require_full(record, "make frames from")
    reset = record.header.reset
    assert reset is not None  # checked above
    h_x, h_y = reset.info["environment"]["fov"]
    hears = (
        reset.info["environment"]["utterances"] == "U1"
        and record.header.metadata.get("level") != _SILENT_FULL
    )
    allowed = reset.info["budget"]
    found = []
    changed: tuple[Position, ...]
    for index, world in enumerate(worlds(record)):
        if index == 0:
            info, observation, heard = reset.info, reset.observations[AGENT], ""
            used, changed = 0, ()
        else:
            step = record.steps[index - 1]
            assert step.transition is not None  # a full record's steps all completed
            info, observation = step.transition.info, step.transition.observations[AGENT]
            heard = (step.executed_actions or {})[AGENT].get("utterance", "")
            used, changed = info["budget_used"], tuple((x, y) for x, y, _, _ in info["changed"])
        body_x, body_y = info["body"]
        arm_x, arm_y = info["arm"]
        found.append(
            Frame(
                step=used,
                cells=world.cells(),
                body=(body_x, body_y),
                arm=(arm_x, arm_y),
                view=(body_x - h_x, body_y - h_y, body_x + h_x, body_y + h_y),
                utterance=heard if hears else None,
                changed=changed,
                budget=(used, allowed),
                observation=observation,
            )
        )
    return found


def _require_full(record: Record, doing: str) -> None:
    level = record.header.metadata.get("level")
    if level not in (None, "full", _SILENT_FULL) or record.header.reset is None:
        raise ValueError(
            f"can only {doing} a live or full record; record {record.header.id!r} is "
            f"{level or 'static'}: replay it first"
        )


def _reset_with(reset: ResetResult, keys: tuple[str, ...]) -> ResetResult:
    """The reset with no observations and only `keys` of its information, and, for a wrapper
    record, the wrapper's settings."""
    kept = (*keys, _WRAPPER) if _WRAPPER in reset.info else keys
    return ResetResult(observations={}, info={key: reset.info[key] for key in kept})


def _thin(step: RecordStep, *, utterances: bool) -> RecordStep:
    """A step without what replay rederives: the observation, the step's details, and any
    proposal equal to what was executed; with `utterances` false, without utterances too. A
    wrapper record's step keeps the wrapper's fields of its details, and its rewards."""
    assert step.transition is not None  # a full record's steps all completed
    executed = step.executed_actions or {}
    proposals = {
        agent: _action(value, utterances)
        for agent, value in step.proposals.items()
        if value != executed.get(agent)
    }
    info = step.transition.info
    transition = StepResult(
        observations={},
        rewards=step.transition.rewards,
        episode_terminated=step.transition.episode_terminated,
        episode_truncated=step.transition.episode_truncated,
        info={key: info[key] for key in _WRAPPED if key in info},
    )
    return dataclasses.replace(
        step,
        proposals=proposals,
        executed_actions={agent: _action(value, utterances) for agent, value in executed.items()},
        transition=transition,
    )


def _action(action: Mapping[str, Any], utterances: bool) -> Mapping[str, Any]:
    return action if utterances else {k: v for k, v in action.items() if k != "utterance"}


def _defaulted(step: RecordStep, agent: str) -> bool:
    """Whether `agent` gave no action in time, so what was executed was a default, not its own."""
    timing = step.timing.get(agent)
    return timing is not None and timing.defaulted


def _without_utterances[R: (ResetResult, StepResult)](result: R) -> R:
    observations = {
        agent: {key: value for key, value in seen.items() if key not in _SPOKEN}
        for agent, seen in result.observations.items()
    }
    return dataclasses.replace(result, observations=observations)


def _channelled[R: (ResetResult, StepResult)](result: R, fields: Mapping[str, Any]) -> R:
    """`result` with the wrapper's channel `fields` added to each observation."""
    observations = {agent: {**seen, **fields} for agent, seen in result.observations.items()}
    return dataclasses.replace(result, observations=observations)


def _controller(record: Record, index: int) -> str:
    """Who the observation before step `index` of a wrapper record said controls it, from what the
    record kept; none after the last. A step taken on a request made just before it (its `asked`
    is at it) was the student's when that observation was made: a request is refused when the
    teacher controls the next step already."""
    if index == len(record.steps):
        return "none"
    transition = record.steps[index].transition
    assert transition is not None  # a finished record's steps all completed
    asked = transition.info.get("asked")
    if asked is not None and asked["at"] == index:
        return "student"
    control: str = transition.info[CONTROL]
    return control
