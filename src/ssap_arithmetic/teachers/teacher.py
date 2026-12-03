"""The procedural teacher.

Each step it reads the world from a frame and gives its next step:
1. **Progress** is the step after the furthest semantic step whose required contents are all in
   the world: every cell its checkpoint and the earlier ones write or erase, each as the latest
   of them leaves it. So a step whose cells a later step overwrote still counts as done. A step
   with no checkpoint counts once taught. With none left, it finishes: it looks at what the
   Submit depends on, then submits.
2. **That semantic step is worked out from where the body is**, in order:
   - a look for each cell read before the step that it doesn't know (teachers/knowledge.py);
   - its plan utterance, then its semantic utterance, each a NoOp of its own;
   - its sub-goals, each target reached by the motion compiler (teachers/motion.py), with a look
     for each read made inside the step in its place among them. One knowledge model holds for
     the whole step.
   - a point (`p.point`) reaches its cell as a write does, then says its words instead of
     acting: the one thought said after its actions. It leaves nothing in the world, so working
     a step out again points again, and a point is never repaired.
3. **Utterances** go where their level puts them:
   - only the levels in `levels` speak, and nothing is said under U0 or without NoOp;
   - every thought is a NoOp of its own, said before the actions it is about: a sub-goal's
     `say`, then `goto` when the body must move toward an out-of-view target, and a look's
     `need` before its moves;
   - so actions say nothing, unless the step level speaks: then each says its phrase ("move E",
     "move arm 1 -2", "write 2");
   - an utterance longer than L_u is split, its leading chunks as NoOps just before it.

It is state-driven, so one policy gives the canonical trajectory and repairs. Before carrying
on, it undoes, nearest first, whatever differs from the **expected world** in the cells the
procedure **owns**: the problem's cells, the layout's fields, and every cell the procedure reads,
writes or erases. The expected world is:
- the layout, plus the checkpoints of the semantic steps before the one in progress;
- plus any of the step in progress's own cells already holding what that step leaves, so partial
  work toward it is kept.

A cell that should be empty is erased (the `undo` template); an input cell that was edited is
rewritten from the inputs (the `restore` template). The taught order is enforced, so a correct
digit written ahead of its step is undone too; but marks outside the owned cells are the
student's own working and are left alone. Repairs may use the whole world, out of view included:
the student made what is repaired.

The teacher follows the semantic step it worked out while the world is what its own steps should
leave. If the world is anything else (something else acted), it works out again, from the world,
what to undo and how the step goes on. Each step says whether the teacher is repairing, and
whether it would hand control back (`hand_back`): at the first step after a repair, or once the
repaired semantic step is done.

A **placeholder** (`p.todo`) can't be taught. Repairs still come first, but on reaching the first
pending placeholder, before the semantic step it is in or before (or the Submit), the teacher
raises `Placeholder`. In SSAPling's loop the record is then kept, failed, with the reason
"Placeholder: DESCRIPTION".

Under **`knowledge: focus`** the teacher also holds a focus, a rectangle in the view
(teachers/knowledge.py), and knows only what is inside the focus it held when it began working
out the step, and what it read in the semantic step:
- each cell read for the first time in the semantic step joins the focus, and so does each write's
  or erase's target, after any body moves and before the first action at it;
- a look still says `need` and `found` under U1, and its body moves only to bring a cell out of
  view into view, as under `fixed`; the focus change itself takes no step, so U0's actions are
  `fixed`'s;
- the cells that joined since the previous step make one box, the step's focus change, reported
  as `about["focus"]` (None when nothing joined, or the box is the focus already held);
- the focus persists in the view, moving with the body as the arm does, and restarts at the arm's
  cell at the start and whenever the teacher works out again from a world it didn't expect, since
  whatever acted may have looked anywhere.

With a **reward policy** (`reward`) the teacher also makes, at reset, the episode's `rewards`
(teachers/rewards.py), from its tree's named criteria and the layout. They change nothing it does;
without a policy there are none. A `custom` policy's function is loaded when the teacher is built,
so a bad name is refused at once.

For **probes and prompts** it answers two more questions about a world, read-only:
`facts(frame)`, the facts its procedure declares (`p.fact`) that hold at its progress there; and
`needs_repair(frame)`, whether it would repair something there first.
"""

import dataclasses
import functools
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ssapling.core import load_named, validate_settings

from ssap_arithmetic.environments import EMPTY, Frame, WorkspaceSettings
from ssap_arithmetic.tasks.criteria import named_criteria_from

from .contracts import TeachingTask
from .knowledge import FixedKnowledge, FocusKnowledge, Rect, view_cell
from .motion import approach, approach_keeping
from .procedure import run_procedure
from .rewards import RewardFunction, Rewards
from .settings import TeacherSettings
from .types import Position, Read, SemanticStep, Subgoal, Tree
from .utterances import Templates, split

NOOP: Mapping[str, Any] = {"type": "noop"}
FOCUS: Mapping[str, Any] = {"type": "focus"}
"""A cell joining the focus, under `focus`: planned among the steps, never given as one."""

State = tuple[tuple[tuple[int, int, int], ...], Position, Position]
"""The world as the teacher checks it: the written cells, the body and the arm."""


class Placeholder(Exception):  # noqa: N818 (the record says "Placeholder: <description>")
    """The teacher reached a placeholder, which it can't teach: the message is its description."""


@dataclass(frozen=True)
class TeacherStep:
    """The teacher's next step.

    Attributes:
        action: The action, with its "utterance" when it says something.
        about: What the step serves: its semantic step (None while finishing), its sub-goal
            (look, write, erase, point, think or submit; None for a plan or semantic utterance), its
            level, the sub-goal's target cell, whether the teacher is repairing and would hand
            control back, the template its utterance came from, if any, and the sub-goal's
            index within its semantic step (None for a look, a repair, a plan or semantic
            utterance, or the Submit). Under `knowledge: focus`, also the focus change made
            before the step (None when it is unchanged).
    """

    action: Mapping[str, Any]
    about: Mapping[str, Any]


@dataclass(frozen=True)
class _Planned:
    """A step worked out but not yet given."""

    action: Mapping[str, Any]
    utterance: str | None
    level: str
    semantic_step: int | None
    subgoal: str | None
    target: Position | None
    repairing: bool = False
    template: str | None = None  # the template its utterance came from, if any
    subgoal_index: int | None = None  # its place among its semantic step's sub-goals
    focus: Rect | None = None  # a FOCUS mark's cell; on a step, the focus change before it


class ProceduralTeacher:
    """Teaches a task's procedure, one step at a time, from the world it sees.

    Args:
        task: The task, with its procedure and templates.
        settings: `TeacherSettings`, or a mapping of them.

    Raises:
        ConfigError: The settings are invalid.
        ValueError: A custom reward's function can't be loaded.
    """

    replans = True
    """Whether the teacher works out again from the world when it isn't what its steps should
    have left."""

    def __init__(
        self,
        task: TeachingTask,
        settings: TeacherSettings | Mapping[str, Any] | None = None,
    ) -> None:
        self.task = task
        self.settings = validate_settings(TeacherSettings, settings or {})
        self.templates = Templates(task.templates)
        self.tree: Tree | None = None
        self.rewards: Rewards | None = None
        """The episode's rewards under the reward policy, made at reset; None without one."""
        named = None if self.settings.reward is None else self.settings.reward.custom
        self._custom: RewardFunction | None = (
            None if named is None else load_named(named, "custom reward")
        )

    def reset(self, inputs: Any) -> None:
        """Start a problem: lay it out and run the procedure to get its tree."""
        layout = self.task.lay_out(inputs)
        self.tree = run_procedure(self.task.procedure, layout)
        self._layout = {(x, y): symbol for x, y, symbol in layout.cells}
        self._fields = {cell: name for name, cells in layout.fields.items() for cell in cells}
        self._owned = _owned(self.tree, self._layout, self._fields)
        self._last_write = {
            (x, y): step.index for step in self.tree.steps for x, y, _ in step.checkpoint
        }  # the last semantic step to write or erase each cell
        self._queue: list[_Planned] = []
        self._expected: State | None = None
        self._done: set[int] = set()  # semantic steps with no checkpoint, once taught
        self._repairing = False  # since the last hand-back
        self._repaired: int | None = None  # the semantic step in progress at the last repair
        self._in_progress: int | None = None  # the semantic step of the last step it taught
        # Under focus: the focus once the steps worked out so far are taken (None: restart at
        # the arm), the focus held when the step being worked out began, and cells that joined
        # after the last step worked out, which join the next one.
        self._held: Rect | None = None
        self._start: Rect = (0, 0, 0, 0)
        self._carry: list[Rect] = []
        reward = self.settings.reward  # changes nothing the teacher does
        self.rewards = None
        if reward is not None:
            self.rewards = Rewards(
                reward, named_criteria_from(self.tree), self._layout, self._custom
            )

    def facts(self, frame: Frame) -> dict[str, str]:
        """The facts holding in the world `frame` shows: those of the semantic step in
        progress there and the steps before it (`Tree.facts`). It changes nothing the teacher
        does."""
        assert self.tree is not None  # the teacher is reset first
        world = {(x, y): symbol for x, y, symbol in frame.cells}
        return self.tree.facts(self._progress(world))

    def problem_in_view(self, body: Position, view: tuple[int, int]) -> bool:
        """Whether a cell the procedure owns is in a view of radii `view` around `body`: when none
        is, the body has walked off the problem, and the teacher moves it back first."""
        assert self.tree is not None  # the teacher is reset first
        h_x, h_y = view
        x, y = body
        return any(abs(cx - x) <= h_x and abs(cy - y) <= h_y for cx, cy in self._owned)

    def needs_repair(self, frame: Frame) -> bool:
        """Whether the world `frame` shows needs repair: an owned cell differs from the expected
        world, so the teacher would undo it first. It changes nothing the teacher does."""
        assert self.tree is not None  # the teacher is reset first
        world = {(x, y): symbol for x, y, symbol in frame.cells}
        progress = self._progress(world)
        return bool(self._inconsistent(world, self._expected_world(progress), progress))

    @property
    def _focusing(self) -> bool:
        return self.settings.knowledge == "focus"

    @property
    def _moves_back(self) -> bool:
        return self.settings.off_problem == "move_back"

    def next_step(self, frame: Frame, environment: WorkspaceSettings) -> TeacherStep:
        """The next step, given the world as `frame` shows it, in a workspace with
        `environment`'s settings.

        Raises:
            Placeholder: Nothing is left to repair, and the next thing to teach is a pending
                placeholder, or comes after one.
            RuntimeError: The teacher hasn't been reset with a problem.
            ValueError: An utterance needs a template the file lacks, or has a sentence longer
                than L_u.
        """
        if self.tree is None:
            raise RuntimeError("reset the teacher with a problem's inputs first")
        state: State = (frame.cells, frame.body, frame.arm)
        world = {(x, y): symbol for x, y, symbol in frame.cells}
        # Progress replays every earlier checkpoint, so it is worked out only where it is used:
        # to work out what comes next, and while a repair is under way.
        progress: int | None = None
        known = False
        if not self._queue or (self.replans and state != self._expected):
            if state != self._expected:  # the start, or something else acted: look from the arm
                self._held, self._carry = None, []
            progress, known = self._resume(world), True
            self._queue = self._work_out(world, progress, frame, environment)
            while not self._queue:  # a step with no checkpoint and nothing said: passed over
                assert progress is not None
                assert not self.tree.steps[progress].checkpoint
                self._done.add(progress)
                progress = self._resume(world)
                self._queue = self._work_out(world, progress, frame, environment)
        planned = self._queue.pop(0)
        if not known and (planned.repairing or self._repairing):
            progress = self._resume(world)  # before the step is marked done
        if planned.semantic_step is not None and not planned.repairing:
            self._in_progress = planned.semantic_step
            if not self._queue:
                self._done.add(planned.semantic_step)
        self._expected = _after(state, planned.action)
        action = dict(planned.action)
        if planned.utterance is not None:
            action["utterance"] = planned.utterance
        about: dict[str, Any] = {
            "semantic_step": planned.semantic_step,
            "subgoal": planned.subgoal,
            "level": planned.level,
            "target": planned.target,
            "repairing": planned.repairing,
            "hand_back": self._hand_back(planned, progress),  # reads it only during a repair
            "template": planned.template,
            "subgoal_index": planned.subgoal_index,
        }
        if self._focusing:
            about["focus"] = planned.focus
        return TeacherStep(action, about)

    def _hand_back(self, planned: _Planned, progress: int | None) -> bool:
        """Whether this step is where the teacher would return control after a repair: the
        first step after it (`after_repair`), or the first once the semantic step in progress
        at the repair is done (`after_next_step`)."""
        if planned.repairing:
            self._repairing, self._repaired = True, progress
            return False
        if not self._repairing:
            return False
        done = self._repaired is None or progress is None or progress > self._repaired
        if self.settings.hand_back == "after_repair" or done:
            self._repairing = False
            return True
        return False

    # Working out a semantic step

    def _knowledge(self, view: tuple[int, int]) -> FixedKnowledge:
        """A new knowledge model, for one semantic step, under the `knowledge` setting."""
        if self._focusing:
            return FocusKnowledge(*view, self._start)
        return FixedKnowledge(*view)

    def _work_out(
        self,
        world: Mapping[Position, int],
        progress: int | None,
        frame: Frame,
        environment: WorkspaceSettings,
    ) -> list[_Planned]:
        """The steps to take next: the moves back to the problem, if the body walked off it and
        the teacher moves back; else the repairs, if anything is inconsistent; else the rest of
        the semantic step in progress; else the finish. A pending placeholder stops it, after any
        repairs."""
        assert self.tree is not None  # next_step checked
        speaking = environment.utterances == "U1" and environment.noop
        levels = self.settings.levels

        def speaks(level: str) -> bool:
            return speaking and level in levels

        h_x, h_y = environment.fov
        if self._held is None:  # a restart: the focus is the arm's cell
            column, row = view_cell(frame.arm, frame.body, h_x, h_y)
            self._start = (column, row, column, row)
        else:
            self._start = self._held
        expected = self._expected_world(progress)
        undo = self._inconsistent(world, expected, progress)
        here = len(self.tree.steps) if progress is None else progress
        if self._moves_back and not self.problem_in_view(frame.body, (h_x, h_y)):
            planned = self._back(frame.body, (h_x, h_y), progress)
        elif undo:
            planned = self._repair(
                undo, world, expected, frame.body, frame.arm, (h_x, h_y), speaks, progress
            )
        elif self.tree.pending and here >= self.tree.pending[0].at:
            raise Placeholder(self.tree.pending[0].description)
        elif progress is None:
            planned = self._finish(world, frame.body, frame.arm, (h_x, h_y), speaks)
        else:
            planned = self._semantic_step(
                self.tree.steps[progress], world, frame.body, frame.arm, (h_x, h_y), speaks
            )
        voiced = self._voice(planned, environment, speaking and "step" in levels)
        return self._focus(voiced) if self._focusing else voiced

    def _focus(self, voiced: list[_Planned]) -> list[_Planned]:
        """Fold the FOCUS marks into the steps after them: the cells that joined since the
        previous step make one box, the step's focus change, unless it is the focus already
        held. After a restart, the first step always has one: its box, or the arm's cell. Marks
        after the last step wait for the next step worked out."""
        given: list[_Planned] = []
        joined, self._carry = self._carry, []
        for step in voiced:
            if step.action["type"] == FOCUS["type"]:
                assert step.focus is not None  # a mark's cell
                joined.append(step.focus)
                continue
            change = None
            if joined or self._held is None:
                box = _bounding(joined) if joined else self._start
                if box != self._held:
                    change = box
                self._held, joined = box, []
            given.append(dataclasses.replace(step, focus=change))
        self._carry = joined
        return given

    def _expected_world(self, progress: int | None) -> dict[Position, int]:
        """The layout, plus the checkpoints of every semantic step before `progress` (every
        step, when all are done), each written over the last."""
        assert self.tree is not None
        expected = dict(self._layout)
        for step in self.tree.steps[:progress]:
            for x, y, symbol in step.checkpoint:
                if symbol == EMPTY:
                    expected.pop((x, y), None)
                else:
                    expected[x, y] = symbol
        return expected

    def _inconsistent(
        self,
        world: Mapping[Position, int],
        expected: Mapping[Position, int],
        progress: int | None,
    ) -> list[Position]:
        """The owned cells that differ from the expected world, other than the step in
        progress's own cells already holding what it leaves."""
        assert self.tree is not None
        own = {} if progress is None else self.tree.steps[progress].checkpoint
        done_already = {(x, y): symbol for x, y, symbol in own}
        undo = []
        for cell in sorted((set(world) | set(expected)) & self._owned):
            have = world.get(cell, EMPTY)
            if have == expected.get(cell, EMPTY) or done_already.get(cell) == have:
                continue
            undo.append(cell)
        return undo

    def _repair(
        self,
        undo: list[Position],
        world: Mapping[Position, int],
        expected: Mapping[Position, int],
        body: Position,
        arm: Position,
        view: tuple[int, int],
        speaks: Callable[[str], bool],
        k: int | None,
    ) -> list[_Planned]:
        """Undo each inconsistent cell, nearest the body first: erase what should be empty, and
        rewrite an edited input cell. Each is said first: what is wrong with the cell, then what
        the teacher will do, in the first person."""
        planned: list[_Planned] = []
        remaining = list(undo)
        while remaining:
            cell = min(remaining, key=lambda c: (_distance(c, body), -c[1], c[0]))
            remaining.remove(cell)
            field = self._fields.get(cell)
            want = expected.get(cell, EMPTY)
            if want == EMPTY:
                template, values = "undo", {"found": chr(world[cell])}
                subgoal = Subgoal("erase", cell, None, field)
            else:
                template, values = "restore", {"value": chr(want)}
                subgoal = Subgoal("write", cell, want, field)
            wrong, details = self._wrong(cell, world.get(cell, EMPTY), want, k)
            explain = _if(
                speaks("subgoal"), functools.partial(self.templates.say, wrong, **details)
            )
            if explain is not None:
                planned.append(
                    _Planned(NOOP, explain, "subgoal", k, subgoal.kind, cell, True, wrong)
                )
            say = _if(speaks("subgoal"), functools.partial(self.templates.say, template, **values))
            subgoal = dataclasses.replace(subgoal, say=say)
            went, body, arm = self._go(
                subgoal, body, arm, view, speaks, k, repairing=True, template=template
            )
            planned += went
        return planned

    def _back(self, body: Position, view: tuple[int, int], k: int | None) -> list[_Planned]:
        """Back toward the problem, the body having walked off it: toward the owned cell nearest
        the body (the fewest moves to bring it into view; a tie to the higher row, then the
        left), until it is in view. The moves are repairing, with no thought before them."""
        h_x, h_y = view

        def moves(cell: Position) -> int:  # the body's moves that bring `cell` into view
            return max(abs(cell[0] - body[0]) - h_x, abs(cell[1] - body[1]) - h_y)

        target = min(self._owned, key=lambda c: (moves(c), -c[1], c[0]))
        return [
            _Planned(
                {"type": "move_body", "dx": dx, "dy": dy}, None, "step", k, "look", target, True
            )
            for dx, dy in approach(target, body, h_x, h_y)
        ]

    def _walk(self, target: Position, body: Position, view: tuple[int, int]) -> list[Position]:
        """The moves that bring `target` into view: under `move_back`, a walk that keeps the
        problem in view; otherwise the motion compiler's."""
        if not self._moves_back:
            return approach(target, body, *view)
        return approach_keeping(target, body, *view, lambda cell: self.problem_in_view(cell, view))

    def _wrong(
        self, cell: Position, found: int, want: int, progress: int | None
    ) -> tuple[str, dict[str, str]]:
        """What is wrong with `cell`, holding `found` where the expected world has `want`: the
        template that says so, and its values. `wrong` when it holds something other than what
        belongs there (`want`, or else what the procedure writes there next);
        `missing` when what belongs there was erased; `early` when it holds what a later step
        writes there; `stray` when the procedure never writes there again."""
        assert self.tree is not None
        if want != EMPTY:
            if found == EMPTY:
                return "missing", {"value": chr(want)}
            return "wrong", {"found": chr(found), "value": chr(want)}
        to_come = () if progress is None else self.tree.steps[progress:]
        writes = (symbol for step in to_come for x, y, symbol in step.checkpoint if (x, y) == cell)
        later = next(writes, EMPTY)
        if later == EMPTY:
            return "stray", {"found": chr(found)}
        if later == found:
            return "early", {"found": chr(found)}
        return "wrong", {"found": chr(found), "value": chr(later)}

    def _progress(self, world: Mapping[Position, int]) -> int | None:
        """The first semantic step not done: the one after the furthest step whose required
        contents are all in the world, skipping steps with no checkpoint once taught. An
        untaught step with no checkpoint stops the search.

        One pass, keeping the required contents so far and how many of their cells the world
        differs in. It stops once no later step writes a cell that differs, as none can then be
        reached: for a procedure that never overwrites, right after the first step missing.
        """
        assert self.tree is not None
        need: dict[Position, int] = {}
        differ = 0
        reached = -1
        fixable = -1  # the last step that writes a cell found differing
        for step in self.tree.steps:
            if differ and step.index > fixable:
                break
            if not step.checkpoint:
                if step.index not in self._done:
                    break
                continue
            for x, y, symbol in step.checkpoint:
                have = world.get((x, y), EMPTY)
                if (x, y) in need and have != need[x, y]:
                    differ -= 1
                need[x, y] = symbol
                if have != symbol:
                    differ += 1
                    fixable = max(fixable, self._last_write[x, y])
            if differ == 0:
                reached = step.index
        for step in self.tree.steps[reached + 1 :]:
            if step.checkpoint or step.index not in self._done:
                return step.index
        return None

    def _resume(self, world: Mapping[Position, int]) -> int | None:
        """Where to go on from: `_progress`'s first step not done, or the step in progress
        before something else acted, when that step's checkpoint is not in the world though a
        later one is, and going on from it undoes no more than `_progress`'s would: so a
        temporary write of that step (a last carry of 0, erased by the next) is written again,
        and every checkpoint state appears."""
        progress = self._progress(world)
        k = self._in_progress
        if k is None or k in self._done or (progress is not None and k >= progress):
            return progress
        if self._present(k, world):
            return progress
        keeps = self._inconsistent(world, self._expected_world(progress), progress)
        if self._inconsistent(world, self._expected_world(k), k) != keeps:
            return progress  # a later step's world, reached without the teacher
        return k

    def _present(self, k: int, world: Mapping[Position, int]) -> bool:
        """Whether semantic step k's required contents are all in the world."""
        assert self.tree is not None
        need: dict[Position, int] = {}
        for step in self.tree.steps[: k + 1]:
            for x, y, symbol in step.checkpoint:
                need[x, y] = symbol
        return all(world.get(cell, EMPTY) == symbol for cell, symbol in need.items())

    def _semantic_step(
        self,
        step: SemanticStep,
        world: Mapping[Position, int],
        body: Position,
        arm: Position,
        view: tuple[int, int],
        speaks: Callable[[str], bool],
    ) -> list[_Planned]:
        k = step.index
        knowledge = self._knowledge(view)  # one knowledge model for the whole semantic step

        def looks(after: int | None) -> list[_Planned]:
            nonlocal body, arm
            reads = tuple(read for read in step.reads if read.after == after)
            went, body, arm = self._reads(reads, world, body, arm, view, speaks, k, knowledge)
            return went

        planned = looks(None)
        if step.plan is not None:
            planned.append(_Planned(NOOP, _if(speaks("plan"), step.plan), "plan", k, None, None))
        if step.say is not None:
            said = _if(speaks("semantic"), step.say)
            planned.append(_Planned(NOOP, said, "semantic", k, None, None))
        for i, subgoal in enumerate(step.subgoals):
            planned += looks(i)
            if subgoal.kind == "think":
                said = _if(speaks("subgoal"), subgoal.say)
                think = _Planned(NOOP, said, "subgoal", k, "think", None, subgoal_index=i)
                planned.append(think)
                continue
            assert subgoal.cell is not None
            leaves = subgoal.symbol if subgoal.kind == "write" else EMPTY
            if subgoal.kind != "point" and world.get(subgoal.cell, EMPTY) == leaves:
                continue  # done already, before a replan (a point leaves nothing to show it)
            went, body, arm = self._go(subgoal, body, arm, view, speaks, k)
            planned += [dataclasses.replace(each, subgoal_index=i) for each in went]
        planned += looks(len(step.subgoals))
        return planned

    def _finish(
        self,
        world: Mapping[Position, int],
        body: Position,
        arm: Position,
        view: tuple[int, int],
        speaks: Callable[[str], bool],
    ) -> list[_Planned]:
        assert self.tree is not None
        reads = self.tree.final_reads
        knowledge = self._knowledge(view)
        planned, body, arm = self._reads(reads, world, body, arm, view, speaks, None, knowledge)
        planned.append(_Planned({"type": "submit"}, None, "step", None, "submit", None))
        return planned

    def _reads(
        self,
        reads: tuple[Read, ...],
        world: Mapping[Position, int],
        body: Position,
        arm: Position,
        view: tuple[int, int],
        speaks: Callable[[str], bool],
        k: int | None,
        knowledge: FixedKnowledge,
    ) -> tuple[list[_Planned], Position, Position]:
        """A look for each read of a cell the teacher doesn't know, under `knowledge`, the
        knowledge model for one semantic step. Under focus, each cell read for the first time
        in the semantic step joins the focus, once in view (in the knowledge's view, which
        `view` moves the body for)."""
        planned: list[_Planned] = []
        for read in reads:
            known = knowledge.knows(read.cell, body)
            if not known:
                need = _if(
                    speaks("subgoal"), functools.partial(self.templates.say, "need", what=read.what)
                )
                if need is not None:
                    planned.append(
                        _Planned(NOOP, need, "subgoal", k, "look", read.cell, False, "need")
                    )
                for dx, dy in self._walk(read.cell, body, view):
                    move = {"type": "move_body", "dx": dx, "dy": dy}
                    planned.append(_Planned(move, None, "step", k, "look", read.cell))
                    body, arm = _moved(body, dx, dy), _moved(arm, dx, dy)
            if self._focusing and not knowledge.remembers(read.cell):
                radii = (knowledge.h_x, knowledge.h_y)
                planned.append(_mark(read.cell, body, radii, k, "look"))
            if not known:
                value = world.get(read.cell)
                shown = "empty" if value is None else chr(value)
                found = _if(
                    speaks("subgoal"),
                    functools.partial(self.templates.say, "found", what=read.what, value=shown),
                )
                planned.append(
                    _Planned(NOOP, found, "subgoal", k, "look", read.cell, False, "found")
                )
            knowledge.remember(read.cell)
        return planned, body, arm

    def _go(
        self,
        subgoal: Subgoal,
        body: Position,
        arm: Position,
        view: tuple[int, int],
        speaks: Callable[[str], bool],
        k: int | None,
        repairing: bool = False,
        template: str | None = None,
    ) -> tuple[list[_Planned], Position, Position]:
        """Reach a write's or erase's cell and act there. Its thoughts come first, each a NoOp:
        the sub-goal's say, then `goto` if the body must move. Then the actions: body moves only
        if the cell is out of view, a MoveArm unless the arm is there, then the write or erase.
        Under focus, the cell joins the focus after the body moves, before the arm acts."""
        assert subgoal.cell is not None
        target, kind = subgoal.cell, subgoal.kind
        planned: list[_Planned] = []
        say = _if(speaks("subgoal"), subgoal.say)
        if say is not None and kind != "point":
            planned.append(_Planned(NOOP, say, "subgoal", k, kind, target, repairing, template))
        moves = self._walk(target, body, view)
        field = subgoal.field or "cell"
        goto = _if(
            speaks("subgoal") and bool(moves),
            functools.partial(self.templates.say, "goto", field=field),
        )
        if goto is not None:
            planned.append(_Planned(NOOP, goto, "subgoal", k, kind, target, repairing, "goto"))
        for dx, dy in moves:
            move = {"type": "move_body", "dx": dx, "dy": dy}
            planned.append(_Planned(move, None, "step", k, kind, target, repairing))
            body, arm = _moved(body, dx, dy), _moved(arm, dx, dy)
        if self._focusing:
            planned.append(_mark(target, body, view, k, kind))
        if arm != target:
            offset = {"type": "move_arm", "dx": target[0] - body[0], "dy": target[1] - body[1]}
            planned.append(_Planned(offset, None, "step", k, kind, target, repairing))
            arm = target
        if kind == "point":  # its words once the arm is there, and nothing written
            if say is not None:
                planned.append(_Planned(NOOP, say, "subgoal", k, kind, target))
            return planned, body, arm
        action: dict[str, Any] = {"type": "erase"}
        if kind == "write":
            action = {"type": "write", "symbol": subgoal.symbol}
        planned.append(_Planned(action, None, "step", k, kind, target, repairing))
        return planned, body, arm

    def _voice(
        self, planned: list[_Planned], environment: WorkspaceSettings, step_level: bool
    ) -> list[_Planned]:
        """Drop NoOps with nothing to say, give silent actions their step phrase when the step
        level speaks, and split anything longer than L_u."""
        voiced: list[_Planned] = []
        for step in planned:
            if step.action["type"] == FOCUS["type"]:  # folded into the next step (_focus)
                voiced.append(step)
                continue
            if step.action["type"] == "noop" and step.utterance is None:
                continue
            if step.utterance is None and step_level:
                phrase, kind = self.templates.step(step.action), step.action["type"]
                step = dataclasses.replace(step, utterance=phrase, template=f"step.{kind}")
            if step.utterance is None:
                voiced.append(step)
                continue
            limit = environment.max_utterance_length
            assert limit is not None  # under U1, where anything is said
            *leading, last = split(step.utterance, limit)
            voiced += [dataclasses.replace(step, action=NOOP, utterance=c) for c in leading]
            voiced.append(dataclasses.replace(step, utterance=last))
        return voiced


def _if(speaking: bool, said: str | Callable[[], str] | None) -> str | None:
    """`said` if the level speaks, else None; a callable is called only when it does, so a
    template that is never said is never needed."""
    if not speaking or said is None:
        return None
    return said() if callable(said) else said


def _owned(
    tree: Tree, layout: Mapping[Position, int], fields: Mapping[Position, str]
) -> set[Position]:
    """The cells the procedure owns: the problem's cells, the layout's fields, and every cell it
    reads, writes or erases. Anything else is the student's own working."""
    owned = set(layout) | set(fields)
    for step in tree.steps:
        owned |= {read.cell for read in step.reads}
        owned |= {(x, y) for x, y, _ in step.checkpoint}
    owned |= {read.cell for read in tree.final_reads}
    return owned


def _mark(
    cell: Position, body: Position, view: tuple[int, int], k: int | None, subgoal: str
) -> _Planned:
    """A FOCUS mark: `cell` joins the focus, seen from a body at `body` in a view of radii
    `view`."""
    column, row = view_cell(cell, body, *view)
    return _Planned(FOCUS, None, "step", k, subgoal, cell, focus=(column, row, column, row))


def _bounding(boxes: list[Rect]) -> Rect:
    """The smallest rectangle holding every box."""
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def _distance(cell: Position, body: Position) -> int:
    """How many body moves apart two cells are, diagonals counting as one."""
    return max(abs(cell[0] - body[0]), abs(cell[1] - body[1]))


def _moved(position: Position, dx: int, dy: int) -> Position:
    return position[0] + dx, position[1] + dy


def _after(state: State, action: Mapping[str, Any]) -> State:
    """The world as `action` should leave it."""
    cells, body, arm = state
    kind = action["type"]
    if kind == "move_body":
        dx, dy = action["dx"], action["dy"]
        body, arm = _moved(body, dx, dy), _moved(arm, dx, dy)
    elif kind == "move_arm":
        arm = (body[0] + action["dx"], body[1] + action["dy"])
    elif kind in ("write", "erase"):
        world = {(x, y): symbol for x, y, symbol in cells}
        if kind == "write":
            world[arm] = action["symbol"]
        else:
            world.pop(arm, None)
        cells = tuple(sorted((x, y, symbol) for (x, y), symbol in world.items()))
    return cells, body, arm
