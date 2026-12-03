"""Checking a teacher.

Plain functions over demonstrations of a list of problems under a list of conditions (a view,
each under U0 and U1). Each returns a `Result`.

| Check | Asks |
| --- | --- |
| `answers` | Does every demonstration end correct? |
| `semantic_writes` | Are the cells written exactly the tree's checkpoints, in order? |
| `observability` | Do two moments the student can't tell apart get the same next step? |
| `context` | Does the longest semantic step fit within C_max, in interaction steps? |
| `utterances` | Does the longest sentence fit L_u, and which templates went unused? |
| `recovery` | After random perturbations, does the teacher repair, hand back and end correct? |
| `problem_in_view` | Does every step of every demonstration keep the problem in view? |

The probes measure and show, with no verdict: `t_teach`, and `render_trajectory`.

`TeacherCheckSettings` say what to check a teacher on, and `subject_from` makes the subject they
describe: the listed problems and the samples. `CHECKS` runs each of the seven on a subject. The
teacher pass (data/verify.py) runs `answers` and `semantic_writes` on every item's
demonstrations, and every check in `CHECKS` but `context` on each task's check settings.

A failing check says where its first wrong step is (`Result.first`), enough to make that
demonstration again:
- `answers`: in the first demonstration that didn't end correct, the first step that writes
  something its checkpoints don't have next; else its last step;
- `semantic_writes`: the first such step;
- `observability`: the later of the first conflict's two moments;
- `context`: the first step of the semantic step longer than C_max;
- `utterances`: the first step that says the sentence longer than L_u;
- `recovery`: in the first perturbed demonstration that didn't recover, its first perturbed
  step;
- `problem_in_view`: in the first demonstration that left the problem, the step that left it
  (the first step, if it started off it).
"""

import json
import random
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import zip_longest
from typing import Any

from ssapling.core import setting, validate_settings
from ssapling.data import Record

from ssap_arithmetic.environments import AGENT, EMPTY, WorkspaceSettings
from ssap_arithmetic.tasks import load_task

from .contracts import TeachingTask
from .demonstrate import demonstrate
from .knowledge import Rect
from .procedure import run_procedure
from .settings import TeacherSettings
from .teacher import ProceduralTeacher
from .utterances import Templates


@dataclass(frozen=True)
class Demonstration:
    """A demonstration of one problem under one condition.

    Attributes:
        problem: The problem, named by its inputs as compact JSON.
        condition: The condition, named by its view and U, such as "5x5 U1".
        environment: The workspace settings it ran under.
        record: The demonstration's record.
    """

    problem: str
    condition: str
    environment: Mapping[str, Any]
    record: Record


@dataclass(frozen=True)
class Moment:
    """One step as the student lives it: what it could know, the action taken, the semantic step
    it served, and whether the teacher chose it (and so whether its choice is checked).

    Under `knowledge: fixed`, what it could know is its observation. Under `focus` it is its
    focus, what is inside it, the arm and what was heard (`observation`); `view` is then the
    whole observation, and `focus` the focus change made before the step (None: unchanged).
    """

    observation: Mapping[str, Any]
    action: Mapping[str, Any]
    semantic_step: int | None
    by_teacher: bool = True
    view: Mapping[str, Any] | None = None
    focus: Rect | None = None


@dataclass(frozen=True)
class Where:
    """A step of a demonstration: enough to make it again, since demonstrations are
    deterministic.

    Attributes:
        inputs: The problem.
        environment: The condition, in full.
        step: The step, from 1, as the reports count.
        perturbations: The perturbations it was made with, as `demonstrate` takes them.
    """

    inputs: Any
    environment: Mapping[str, Any]
    step: int
    perturbations: Mapping[int, Mapping[str, Any]] | None = None


@dataclass(frozen=True)
class Result:
    """A check's answer: whether it passed, a one-line finding, evidence, and, when it failed,
    where its first wrong step is."""

    passed: bool
    finding: str
    columns: tuple[str, ...] = ()
    rows: tuple[tuple[Any, ...], ...] = ()
    notes: tuple[str, ...] = ()
    first: Where | None = None


class TeacherSubject:
    """A teacher to check: its task, the problems and conditions to demonstrate it on, and what
    the checks compare against.

    Args:
        task: The task, with its procedure and templates.
        problems: The problems' inputs.
        conditions: The workspace settings to demonstrate under, each in full.
        settings: The teacher's settings.
        c_max: The causal model's context, in interaction steps.
        l_u: The L_u being chosen: the longest sentence must fit it.
        seed: Where the recovery check's random perturbations start.
        perturbations: How many perturbed demonstrations the recovery check runs.
        teacher: Makes the teacher from the task and settings; by default `ProceduralTeacher`.
    """

    def __init__(
        self,
        task: TeachingTask,
        problems: Sequence[Any],
        conditions: Sequence[Mapping[str, Any]],
        settings: TeacherSettings | Mapping[str, Any] | None = None,
        *,
        c_max: int,
        l_u: int,
        seed: int = 0,
        perturbations: int = 20,
        teacher: Callable[[TeachingTask, TeacherSettings], ProceduralTeacher] | None = None,
    ) -> None:
        self.task = task
        self.problems = list(problems)
        self.conditions = [dict(condition) for condition in conditions]
        self.settings = validate_settings(TeacherSettings, settings or {})
        self.c_max = c_max
        self.l_u = l_u
        self.seed = seed
        self.perturbations = perturbations
        self.teacher = teacher or ProceduralTeacher
        self.templates = Templates(task.templates)
        self._demonstrations: list[Demonstration] | None = None

    def demonstrate(
        self,
        problem: Any,
        environment: Mapping[str, Any],
        perturbations: Mapping[int, Mapping[str, Any]] | None = None,
    ) -> Demonstration:
        """A demonstration of `problem` under `environment`, perturbed if asked."""
        record = demonstrate(
            self.task,
            environment,
            self.settings,
            problem,
            record_id=f"{problem_name(problem)} {condition_name(environment)}",
            perturbations=perturbations,
            teacher=self.teacher(self.task, self.settings),
        )
        name, condition = problem_name(problem), condition_name(environment)
        return Demonstration(name, condition, environment, record)

    def demonstrations(self) -> list[Demonstration]:
        """Every problem under every condition, problem by problem; made once."""
        if self._demonstrations is None:
            self._demonstrations = [
                self.demonstrate(problem, condition)
                for problem in self.problems
                for condition in self.conditions
            ]
        return self._demonstrations


@dataclass(frozen=True)
class TeacherCheckSettings:
    """What to check a teacher on: a task's check settings file (configs/teachers/)."""

    task: str = setting(
        description="The task, as MODULE:NAME, imported from the current directory."
    )
    problems: list[dict[str, Any]] = setting(description="The problems' inputs.")
    conditions: list[dict[str, Any]] = setting(
        description="The workspace settings to demonstrate under, without the step limit: each "
        "view under U0 and U1."
    )
    step_limit: dict[str, int | float] = setting(description="The step limit every condition uses.")
    c_max: int = setting(ge=1, description="The causal model's context, in interaction steps.")
    l_u: int = setting(ge=1, description="The L_u being chosen: the longest sentence must fit.")
    teacher: dict[str, Any] = setting(
        default_factory=dict, description="The teacher's settings (TeacherSettings)."
    )
    seed: int = setting(0, description="Where the recovery check's perturbations start.")
    perturbations: int = setting(
        20, ge=1, description="How many perturbed demonstrations the recovery check runs."
    )
    samples: dict[str, Any] | None = setting(
        None,
        description="Problems drawn by the task's generate, added after the listed ones: {params: "
        "[...], per: n, seed: s}, n for each params.",
    )


def subject_from(config: TeacherCheckSettings, **changes: Any) -> "TeacherSubject":
    """The subject the settings describe, with `changes` to its arguments: the listed problems,
    then the samples."""
    task = load_task(config.task)
    problems = config.problems + ([] if config.samples is None else sampled(task, config.samples))
    return _subject(config, task, problems, changes)


def _subject(
    config: TeacherCheckSettings, task: Any, problems: list[Any], changes: Mapping[str, Any]
) -> "TeacherSubject":
    arguments: dict[str, Any] = {
        "c_max": config.c_max,
        "l_u": config.l_u,
        "seed": config.seed,
        "perturbations": config.perturbations,
        **changes,
    }
    return TeacherSubject(
        task,
        problems,
        [{**condition, "step_limit": config.step_limit} for condition in config.conditions],
        config.teacher,
        **arguments,
    )


def sampled(task: Any, samples: Mapping[str, Any]) -> list[Any]:
    """`per` problems for each of the samples' `params`, each from its own seed, made from the
    samples' `seed`, the params and its number, so the same request draws the same problems.
    Params no problem has (an impossible length pair) add none."""
    drawn = []
    for params in samples["params"]:
        for i in range(samples["per"]):
            seed = random.Random(f"{samples['seed']}:{json.dumps(params)}:{i}").getrandbits(32)
            try:
                drawn.append(task.generate(params=params, seed=seed).inputs)
            except ValueError:  # no problem has these params (an impossible length pair)
                break
    return drawn


def problem_name(inputs: Any) -> str:
    return json.dumps(inputs, sort_keys=True, separators=(",", ":"))


def condition_name(environment: Mapping[str, Any]) -> str:
    settings = validate_settings(WorkspaceSettings, environment)
    h_x, h_y = settings.fov
    return f"{2 * h_x + 1}x{2 * h_y + 1} {settings.utterances}"


# The checks


def answers(demonstrations: Sequence[Demonstration], task: TeachingTask | None = None) -> Result:
    """Does every demonstration end correct, under every condition?

    With `task`, a failure points to the first wrong demonstration's first write off its
    checkpoints; without it, or with none, to its last step.
    """
    failed = [d for d in demonstrations if _outcome(d.record) != "correct"]
    if not failed:
        return Result(True, f"All {len(demonstrations)} demonstrations ended correct.")
    first = failed[0]
    step = None if task is None else _first_off_checkpoints(first, task)
    return Result(
        False,
        f"{len(failed)} of {len(demonstrations)} demonstrations didn't end correct.",
        ("problem", "condition", "outcome"),
        tuple((d.problem, d.condition, _outcome(d.record)) for d in failed),
        first=_where(first, len(first.record.steps) if step is None else step),
    )


def semantic_writes(demonstrations: Sequence[Demonstration], task: TeachingTask) -> Result:
    """Are the cells each demonstration writes exactly its tree's checkpoints, in order?"""
    differ = []
    first = None
    for d in demonstrations:
        expected, written, steps = _writes(d, task)
        if written != expected:
            i = next(i for i, (a, b) in enumerate(zip_longest(written, expected)) if a != b)
            got = "nothing" if i >= len(written) else _cell(written[i])
            wanted = "nothing" if i >= len(expected) else _cell(expected[i])
            differ.append((d.problem, d.condition, i + 1, got, wanted))
            if first is None:
                first = _where(d, steps[i] if i < len(steps) else len(d.record.steps))
    if not differ:
        count = sum(len(d.record.steps) for d in demonstrations)
        return Result(
            True,
            f"All {len(demonstrations)} demonstrations wrote exactly their checkpoints "
            f"({count} steps).",
        )
    problem, condition, _, got, wanted = differ[0]
    return Result(
        False,
        f"{len(differ)} of {len(demonstrations)} demonstrations wrote something other than "
        f"their checkpoints; the first, {problem} under {condition}, wrote {got} where its "
        f"checkpoints have {wanted}.",
        ("problem", "condition", "write", "written", "checkpoint"),
        tuple(differ),
        first=first,
    )


def moments(record: Record) -> list[Moment]:
    """The record's steps as the student lived them, under the knowledge model its teacher's
    `about` shows: what the student could know before each step, the action taken, and the
    semantic step the teacher's `about` gave it.

    Under `focus` (a "focus" in any step's `about`), each step holds the focus it changed to, or
    else the last one, persisting; a step that isn't the teacher's changes nothing."""
    assert record.header.reset is not None  # a demonstration's record is a full one
    abouts = [step.diagnostics.get(AGENT) or {} for step in record.steps]
    focusing = any("focus" in about for about in abouts)
    seen = record.header.reset.observations[AGENT]
    held: Rect | None = None
    found = []
    for step, about in zip(record.steps, abouts, strict=True):
        action = (step.executed_actions or {})[AGENT]
        semantic_step, by_teacher = about.get("semantic_step"), bool(about)
        if not focusing:
            found.append(Moment(seen, action, semantic_step, by_teacher))
        else:
            change = about.get("focus")
            change = None if change is None else (change[0], change[1], change[2], change[3])
            held = change or held
            known = {"arm": seen["arm"]}
            if held is not None:
                known = {"focus": held, "cells": focused(seen, held), **known}
            if "utterance" in seen:
                known["utterance"] = seen["utterance"]
            found.append(Moment(known, action, semantic_step, by_teacher, seen, change))
        assert step.transition is not None
        seen = step.transition.observations[AGENT]
    return found


def focused(observation: Mapping[str, Any], focus: Rect) -> tuple[int | None, ...]:
    """The symbols inside `focus` in `observation`'s view, row by row from its top left; None
    for a cell outside the view."""
    columns, rows = len(set(observation["x"])), len(set(observation["y"]))
    cells = observation["cells"]
    left, top, right, bottom = focus
    return tuple(
        cells[row * columns + column] if 0 <= column < columns and 0 <= row < rows else None
        for row in range(top, bottom + 1)
        for column in range(left, right + 1)
    )


def observability(
    trajectories: Mapping[str, Sequence[Moment]],
    demonstrations: Mapping[str, Demonstration] | None = None,
) -> Result:
    """Do two moments the student can't tell apart always get the same next teacher step?

    A moment is indexed by what the student could know then, within the knowledge model's
    memory: what it could know at each step (`Moment.observation`), and its own actions between
    them, since the current semantic step began. Two equal keys with different next steps
    (action or utterance) are a conflict: the teacher used something the student can't have.
    Only the teacher's own steps are judged; any other step still counts as something the
    student did.

    Under `focus` (a moment with a `view`) each step is also judged on where the teacher looks:
    its focus change, against the same window and the whole view, which the student observes
    though its focus is covert. What it does is judged against its focus alone.

    With `demonstrations`, each trajectory's demonstration by the same name, a failure points to
    the later moment of the first conflict.
    """
    first: dict[tuple[Any, ...], tuple[Any, str, int, Mapping[str, Any]]] = {}
    conflicts: list[tuple[Any, ...]] = []
    drawn: tuple[str, ...] = ()
    later: tuple[str, int] | None = None
    steps = 0
    for name, trajectory in trajectories.items():
        window: list[Any] = []
        segment: object = _UNSET
        for i, moment in enumerate(trajectory):
            if moment.semantic_step != segment:
                window, segment = [], moment.semantic_step
            judged = [((*window, _frozen(moment.observation)), _frozen(moment.action))]
            if moment.view is not None:  # under focus: where it looks, on the whole view
                looked = (("focus", moment.focus),)
                judged.insert(0, (("look", *window, _frozen(moment.view)), looked))
            seen = moment.observation if moment.view is None else moment.view
            if moment.by_teacher:
                steps += 1
                for key, chosen in judged:
                    if key not in first:
                        first[key] = (chosen, name, i, seen)
                    elif first[key][0] != chosen:
                        _, other, j, observation = first[key]
                        conflicts.append(
                            (
                                f"{other}, step {j + 1}",
                                f"{name}, step {i + 1}",
                                len(window) // 2,
                                _step(dict(first[key][0])),
                                _step(dict(chosen)),
                            )
                        )
                        if later is None:
                            drawn, later = _drawing(observation), (name, i + 1)
            window += [_frozen(moment.observation), _frozen(moment.action)]
    if not conflicts:
        return Result(True, f"No conflicts among {steps} steps the teacher chose.")
    return Result(
        False,
        f"{len(conflicts)} moments look the same to the student as an earlier one but get a "
        "different next step.",
        ("first", "second", "steps since the semantic step began", "first's step", "second's"),
        tuple(conflicts),
        drawn,
        first=None
        if demonstrations is None or later is None
        else _where(demonstrations[later[0]], later[1]),
    )


def context(demonstrations: Sequence[Demonstration], c_max: int) -> Result:
    """Does the longest semantic step fit within C_max, counted in interaction steps?"""
    length, which, d, start = _longest(demonstrations)
    if length <= c_max:
        return Result(
            True,
            f"The longest semantic step is {which}, {length} steps, within C_max = {c_max}.",
        )
    assert d is not None  # a run longer than C_max >= 1 is in some demonstration
    return Result(
        False,
        f"In {d.problem} under {d.condition}, {which} is {length} steps, longer than "
        f"C_max = {c_max}.",
        first=_where(d, start),
    )


def longest_semantic_step(
    demonstrations: Sequence[Demonstration],
) -> tuple[int, str, str, str]:
    """The longest run of steps serving one semantic step (or the finish): its length, which it
    is, and the problem and condition it is in. The first, on a tie."""
    length, which, d, _ = _longest(demonstrations)
    return length, which, "" if d is None else d.problem, "" if d is None else d.condition


def utterances(demonstrations: Sequence[Demonstration], l_u: int, templates: Templates) -> Result:
    """Does every sentence the teacher says fit within L_u? Its evidence lists the templates
    the demonstrations never used."""
    longest = longest_sentence(demonstrations)
    used = {
        about.get("template")
        for d in demonstrations
        for step in d.record.steps
        if (about := step.diagnostics.get(AGENT))
    }
    speaks_steps = any(str(name).startswith("step.") for name in used)
    unused = sorted(
        name
        for name in templates.names()
        if name not in used and (speaks_steps or not name.startswith("step."))
    )
    notes = (f"Templates never used: {', '.join(unused)}.",) if unused else ()
    if longest is None:
        return Result(True, "Nothing was said.", notes=notes)
    if len(longest) <= l_u:
        return Result(
            True,
            f"Every sentence fits L_u = {l_u}; the longest is {longest!r}, {len(longest)} "
            "characters.",
            notes=notes,
        )
    d, step = next(
        (d, i)
        for d in demonstrations
        for i, said in enumerate(_said(d.record), start=1)
        if longest in _sentences(said)
    )
    return Result(
        False,
        f"The sentence {longest!r} is {len(longest)} characters, longer than L_u = {l_u}.",
        notes=notes,
        first=_where(d, step),
    )


def longest_sentence(demonstrations: Sequence[Demonstration]) -> str | None:
    """The longest sentence any demonstration says; the first, on a tie."""
    longest: str | None = None
    for d in demonstrations:
        for said in _said(d.record):
            for sentence in _sentences(said):
                if longest is None or len(sentence) > len(longest):
                    longest = sentence
    return longest


def recovery(subject: TeacherSubject) -> Result:
    """After random perturbations, does the teacher repair, hand back and still end correct?

    Each perturbation, from the subject's seed, picks a demonstration and a step, then one of:
    a random digit written at the arm, an erase at the arm, a random letter written at a random
    cell in view; or, for a teacher that moves back (`off_problem: move_back`), the body
    walked in a random direction until no cell the procedure owns is in view, which it must move
    back as a repair. Other teachers' perturbations are only the first three kinds.
    """
    rng = random.Random(subject.seed)
    kinds: tuple[str, ...] = ("write", "erase", "mark")
    if subject.settings.off_problem == "move_back":
        kinds += ("wander",)
    canonical = subject.demonstrations()
    failed = []
    first = None
    for _ in range(subject.perturbations):
        d = canonical[rng.randrange(len(canonical))]
        at = rng.randrange(len(d.record.steps))
        kind = rng.choice(kinds)
        h_x, h_y = d.environment["fov"]
        actions: list[dict[str, Any]] = [{"type": "erase"}]
        if kind == "write":
            actions = [{"type": "write", "symbol": ord(rng.choice("0123456789"))}]
        elif kind == "mark":
            offset = {"dx": rng.randint(-h_x, h_x), "dy": rng.randint(-h_y, h_y)}
            letter = ord(rng.choice("abcdefghijklmnopqrstuvwxyz"))
            actions = [{"type": "move_arm", **offset}, {"type": "write", "symbol": letter}]
        assert d.record.header.reset is not None
        inputs = d.record.header.reset.info["inputs"]
        if kind == "wander":
            actions = _walked_off(subject, d, at, rng.choice(DIRECTIONS))
        perturbations = {at + j: action for j, action in enumerate(actions)}
        perturbed = subject.demonstrate(inputs, d.environment, perturbations)
        outcome = _outcome(perturbed.record)
        seen = [step.diagnostics.get(AGENT) or {} for step in perturbed.record.steps]
        repaired = [i for i, about in enumerate(seen) if about.get("repairing")]
        handed = [i for i, about in enumerate(seen) if about.get("hand_back")]
        happened = None
        if outcome != "correct":
            happened = f"ended {outcome}"
        elif kind == "wander" and not repaired:
            happened = "never moved back"
        elif repaired and not any(i > repaired[-1] for i in handed):
            happened = "never handed back"
        if happened is not None:
            failed.append((d.problem, d.condition, f"step {at + 1}: {kind}", happened))
            if first is None:
                first = Where(inputs, d.environment, at + 1, perturbations)
    if not failed:
        return Result(
            True,
            f"All {subject.perturbations} perturbed demonstrations were repaired where needed, "
            "handed back and ended correct.",
        )
    return Result(
        False,
        f"{len(failed)} of {subject.perturbations} perturbed demonstrations didn't recover.",
        ("problem", "condition", "perturbation", "what happened"),
        tuple(failed),
        first=first,
    )


DIRECTIONS = tuple((dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0))
"""The body's eight moves, which recovery's walks off the problem take one of."""


def _walked_off(
    subject: TeacherSubject, d: Demonstration, at: int, direction: tuple[int, int]
) -> list[dict[str, Any]]:
    """MoveBody steps in `direction` from where the body is before step `at` of `d`, until no cell
    the procedure owns is in view (recovery's `wander`)."""
    teacher = subject.teacher(subject.task, subject.settings)
    assert d.record.header.reset is not None  # a demonstration's record is a full one
    reset = d.record.header.reset.info
    teacher.reset(reset["inputs"])
    x, y = reset["body"]
    if at > 0:
        before = d.record.steps[at - 1].transition
        assert before is not None  # a demonstration's steps are complete
        x, y = before.info["body"]
    h_x, h_y = d.environment["fov"]
    dx, dy = direction
    moves: list[dict[str, Any]] = []
    while teacher.problem_in_view((x, y), (h_x, h_y)):
        x, y = x + dx, y + dy
        moves.append({"type": "move_body", "dx": dx, "dy": dy})
    return moves


def problem_in_view(subject: TeacherSubject) -> Result:
    """At the start and after every step of every demonstration, is a cell the procedure owns in
    view? Then the off-problem deviation never fires on the teacher's own behaviour, nor on a
    student that copies it. For a teacher that carries on off the problem, leaving it is no
    deviation, so the demonstrations are made but not looked at."""
    demonstrations = subject.demonstrations()
    if subject.settings.off_problem == "carry_on":
        return Result(
            True,
            "The teacher carries on off the problem (off_problem: carry_on), so leaving it is no "
            "deviation: nothing to check.",
        )
    failed: list[tuple[str, str, str]] = []
    first = None
    for d in demonstrations:
        assert d.record.header.reset is not None  # a demonstration's record is a full one
        reset = d.record.header.reset.info
        teacher = subject.teacher(subject.task, subject.settings)
        teacher.reset(reset["inputs"])
        h_x, h_y = d.environment["fov"]
        bodies = [reset["body"]]
        for step in d.record.steps:
            assert step.transition is not None  # a demonstration's steps are complete
            bodies.append(step.transition.info["body"])
        off = next(
            (
                i
                for i, (x, y) in enumerate(bodies)
                if not teacher.problem_in_view((x, y), (h_x, h_y))
            ),
            None,
        )
        if off is not None:
            failed.append((d.problem, d.condition, "the start" if off == 0 else f"step {off}"))
            if first is None:
                first = _where(d, max(off, 1))
    if not failed:
        return Result(
            True,
            f"Every step of all {len(demonstrations)} demonstrations keeps a cell of the problem "
            "in view.",
        )
    return Result(
        False,
        f"{len(failed)} of {len(demonstrations)} demonstrations leave the problem out of view.",
        ("problem", "condition", "first off"),
        tuple(failed),
        first=first,
    )


def _observability(subject: TeacherSubject) -> Result:
    demonstrations = {f"{d.problem} {d.condition}": d for d in subject.demonstrations()}
    trajectories = {name: moments(d.record) for name, d in demonstrations.items()}
    return observability(trajectories, demonstrations)


CHECKS: dict[str, Callable[[TeacherSubject], Result]] = {
    "answers": lambda subject: answers(subject.demonstrations(), subject.task),
    "semantic-writes": lambda subject: semantic_writes(subject.demonstrations(), subject.task),
    "observability": _observability,
    "context": lambda subject: context(subject.demonstrations(), subject.c_max),
    "utterances": lambda subject: utterances(
        subject.demonstrations(), subject.l_u, subject.templates
    ),
    "recovery": recovery,
    "problem-in-view": problem_in_view,
}
"""The seven teacher checks, in order, each run on a subject."""


# The probes


def t_teach(demonstrations: Sequence[Demonstration]) -> list[tuple[str, str, int]]:
    """T_teach, the teacher's trajectory length, for each problem under each condition."""
    return [(d.problem, d.condition, len(d.record.steps)) for d in demonstrations]


def render_trajectory(record: Record) -> str:
    """A demonstration as a table of step, level, utterance and action, for a person to read."""
    rows = [("step", "level", "utterance", "action")]
    for i, step in enumerate(record.steps, start=1):
        action = (step.executed_actions or {})[AGENT]
        about = step.diagnostics.get(AGENT) or {}
        rows.append(
            (str(i), about.get("level", "-"), action.get("utterance") or "-", _action(action))
        )
    widths = [max(len(row[i]) for row in rows) for i in range(4)]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in rows
    )


# Inside

_UNSET = object()


def _where(d: Demonstration, step: int) -> Where:
    assert d.record.header.reset is not None  # a demonstration's record is a full one
    return Where(d.record.header.reset.info["inputs"], d.environment, step)


def _writes(
    d: Demonstration, task: TeachingTask
) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]], list[int]]:
    """The cells the tree's checkpoints write, in order; the cells the demonstration wrote, in
    order; and the step (from 1) of each of its writes."""
    assert d.record.header.reset is not None  # a demonstration's record is a full one
    tree = run_procedure(task.procedure, task.lay_out(d.record.header.reset.info["inputs"]))
    expected = [cell for step in tree.steps for cell in step.checkpoint]
    written, steps = [], []
    for i, step in enumerate(d.record.steps, start=1):
        if step.transition is not None:
            for x, y, _old, new in step.transition.info["changed"]:
                written.append((x, y, new))
                steps.append(i)
    return expected, written, steps


def _first_off_checkpoints(d: Demonstration, task: TeachingTask) -> int | None:
    """The step (from 1) of the demonstration's first write its checkpoints don't have next."""
    expected, written, steps = _writes(d, task)
    for i, cell in enumerate(written):
        if i >= len(expected) or cell != expected[i]:
            return steps[i]
    return None


def _longest(
    demonstrations: Sequence[Demonstration],
) -> tuple[int, str, Demonstration | None, int]:
    """The longest run of steps serving one semantic step (or the finish): its length, which it
    is, its demonstration and its first step (from 1). The first, on a tie."""
    best: tuple[int, str, Demonstration | None, int] = (0, "no semantic step", None, 0)
    for d in demonstrations:
        run, segment = 0, _UNSET
        for i, step in enumerate(d.record.steps, start=1):
            served = (step.diagnostics.get(AGENT) or {}).get("semantic_step")
            run, segment = (run + 1, segment) if served == segment else (1, served)
            if run > best[0]:
                which = "the finish" if segment is None else f"semantic step {segment}"
                best = (run, which, d, i - run + 1)
    return best


def _said(record: Record) -> list[str]:
    """What each step said, "" for nothing."""
    return [(step.executed_actions or {})[AGENT].get("utterance") or "" for step in record.steps]


def _sentences(said: str) -> list[str]:
    return [sentence for sentence in re.split(r"(?<=\.) ", said) if sentence]


def _outcome(record: Record) -> str:
    last = record.steps[-1].transition if record.steps else None
    if last is not None and "end" in last.info:
        return str(last.info["end"]["outcome"])
    return "unfinished" if record.summary is None else record.summary.status


def _frozen(value: Any) -> Any:
    """`value` as something hashable, equal exactly when `value` is."""
    if isinstance(value, Mapping):
        return tuple(sorted((key, _frozen(item)) for key, item in value.items()))
    if isinstance(value, list | tuple):
        return tuple(_frozen(item) for item in value)
    return value


_NAMES = {"noop": "NoOp", "erase": "Erase", "submit": "Submit"}


def _action(action: Mapping[str, Any]) -> str:
    """An action as the paper writes it, without its utterance."""
    kind = action["type"]
    if kind == "move_body":
        return f"MoveBody({action['dx']}, {action['dy']})"
    if kind == "move_arm":
        return f"MoveArm({action['dx']}, {action['dy']})"
    if kind == "write":
        return f"Write {chr(action['symbol'])!r}"
    return _NAMES[kind]


def _step(action: Mapping[str, Any]) -> str:
    """An action, and what it says, if anything; or, for a look under focus, its focus change."""
    if "type" not in action:
        change = action["focus"]
        return "focus unchanged" if change is None else f"focus {change}"
    said = action.get("utterance")
    return _action(action) if said is None else f"{_action(action)}, saying {said!r}"


def _cell(written: tuple[int, int, int]) -> str:
    """A write as "(x, y) 'symbol'", or "(x, y) erased"."""
    x, y, symbol = written
    return f"({x}, {y}) erased" if symbol == EMPTY else f"({x}, {y}) {chr(symbol)!r}"


def _drawing(observation: Mapping[str, Any]) -> tuple[str, ...]:
    """The first conflict's view, drawn row by row, for a person to compare."""
    cells, xs = observation.get("cells"), observation.get("x")
    if not isinstance(cells, bytes) or not xs:
        return ()
    width = len(set(xs))
    shown = "".join("." if s == EMPTY else chr(s) if 32 < s < 127 else "?" for s in cells)
    rows = [shown[i : i + width] for i in range(0, len(shown), width)]
    return ("The view at the first conflict:", *rows)
