"""The workspace environment: the grid world the student acts in.

It meets SSAPling's environment contract, with one agent, `student`. The body starts each problem
at (0, 0), with the arm on it; x runs right and y runs up. Reset hands the instance's inputs, never
its reference, to the task, which lays out the problem. Each step executes one action, which may
carry an utterance under U1, and uses one step of the step limit.

The workspace never scores. When an episode ends it reports the end rule, the outcome (correct,
wrong, malformed or truncated), the parsed answer and the steps used; the task's SSAPling `score`
judges the outcome against the instance. A task with `read_state` is judged on the
whole state instead: its reading of every field, every written cell, the body and the arm takes
the answer's place.
"""

import math
import numbers
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from ssapling.core import settings_to_dict, validate_settings
from ssapling.environments import ResetResult, StepResult

from .contracts import WorkspaceTask
from .observation import Observer
from .settings import WorkspaceSettings
from .store import CellStore
from .symbols import EMPTY
from .types import Frame, Layout, Position, State

AGENT = "student"

# Each action type, with the arguments it takes besides `type` and an optional `utterance`.
_ARGUMENTS: dict[str, tuple[str, ...]] = {
    "move_body": ("dx", "dy"),
    "move_arm": ("dx", "dy"),
    "write": ("symbol",),
    "erase": (),
    "submit": (),
    "noop": (),
}


class WorkspaceEnvironment:
    """The paper's workspace, driven by one agent, `student`.

    Actions are plain mappings, such as `{"type": "write", "symbol": 52}`. An invalid action
    raises ValueError and changes nothing; a step after the episode has ended raises
    RuntimeError.
    """

    def __init__(
        self, settings: WorkspaceSettings | Mapping[str, Any], task: WorkspaceTask
    ) -> None:
        self.settings = validate_settings(WorkspaceSettings, settings)
        self.task = task
        self._observer = Observer(self.settings)
        self.observation_descriptions = {AGENT: self._observer.description}
        self._started = False

    def reset(self, *, options: Any = None) -> ResetResult:
        """Lay out the problem given by `options`, the instance's inputs, and start an episode.

        Raises:
            ValueError: The step limit can't be worked out, for example a times_teacher_steps
                step limit with no `t_teach` in the inputs.
        """
        layout = self.task.lay_out(options)
        budget = _steps_allowed(self.settings.step_limit, self.task, options)
        world = CellStore()
        for x, y, symbol in layout.cells:
            world.write(x, y, symbol)
        self._world, self._layout, self._inputs = world, layout, options
        self._body: Position = (0, 0)
        self._arm: Position = (0, 0)
        self._heard = ""
        self._used, self._budget = 0, budget
        self._changed: tuple[tuple[int, int, int, int], ...] = ()
        self._over = False
        self._started = True
        self._observation = self._observe()
        info = {
            "environment": settings_to_dict(self.settings),
            "task": {"name": self.task.name, "version": self.task.version},
            "inputs": options,
            "workspace": world.cells(),
            "fields": {name: tuple(cells) for name, cells in layout.fields.items()},
            "answer_fields": tuple(layout.answer_fields),
            "body": self._body,
            "arm": self._arm,
            "budget": budget,
        }
        return ResetResult(observations={AGENT: self._observation}, info=info)

    def step(self, actions: Mapping[str, Any]) -> StepResult:
        """Execute the student's action, keyed by agent id: `{"student": action}`.

        Raises:
            ValueError: The action is invalid. Nothing changes, and no step is used.
            RuntimeError: The episode has ended, or hasn't started.
        """
        self._require_episode()
        if self._over:
            raise RuntimeError("the episode has ended; reset to start another")
        action = self._checked(actions)
        kind = action["type"]
        (body_x, body_y), (arm_x, arm_y) = self._body, self._arm
        changed: tuple[tuple[int, int, int, int], ...] = ()
        if kind == "move_body":
            dx, dy = action["dx"], action["dy"]
            self._body = (body_x + dx, body_y + dy)
            self._arm = (arm_x + dx, arm_y + dy)
        elif kind == "move_arm":
            self._arm = (body_x + action["dx"], body_y + action["dy"])
        elif kind in ("write", "erase"):
            old = self._world.read(arm_x, arm_y)
            new = action["symbol"] if kind == "write" else EMPTY
            if new != old:
                self._world.write(arm_x, arm_y, new)
                changed = ((arm_x, arm_y, old, int(new)),)
        self._heard = action.get("utterance", "")
        self._used += 1
        self._changed = changed
        end = self._end(kind)
        self._observation = self._observe()
        info: dict[str, Any] = {
            "body": self._body,
            "arm": self._arm,
            "changed": changed,
            "budget_used": self._used,
        }
        terminated = truncated = False
        if end is not None:
            info["end"] = end
            self._over = True
            truncated = end["outcome"] == "truncated"
            terminated = not truncated
        return StepResult(
            observations={AGENT: self._observation},
            terminated={AGENT: terminated},
            truncated={AGENT: truncated},
            episode_terminated=terminated,
            episode_truncated=truncated,
            info=info,
        )

    def render(self) -> Frame:
        """The workspace as it is now."""
        self._require_episode()
        body_x, body_y = self._body
        h_x, h_y = self._observer.h_x, self._observer.h_y
        return Frame(
            step=self._used,
            cells=self._world.cells(),
            body=self._body,
            arm=self._arm,
            view=(body_x - h_x, body_y - h_y, body_x + h_x, body_y + h_y),
            utterance=self._heard if self.settings.utterances == "U1" else None,
            changed=tuple((x, y) for x, y, _, _ in self._changed),
            budget=(self._used, self._budget),
            observation=self._observation,
        )

    # Inside a step

    def _observe(self) -> dict[str, Any]:
        return self._observer.observe(self._world, self._body, self._arm, self._heard)

    def _end(self, kind: str) -> dict[str, Any] | None:
        """How the episode ends at this step, or None if it goes on.

        Submit, then a correct answer under `correct` or `either`, then the step limit: so a
        Submit, or an answer completed, on the limit's last step is answered, not truncated.
        """
        rule = self.settings.end
        answer = self._read_answer() if kind == "submit" or rule != "submit" else None
        right = answer is not None and self.task.is_correct(self._inputs, answer)
        if kind == "submit":
            outcome = "malformed" if answer is None else "correct" if right else "wrong"
        elif right:
            outcome = "correct"
        elif self._used >= self._budget:
            answer, outcome = None, "truncated"
        else:
            return None
        return {"rule": rule, "outcome": outcome, "answer": answer, "steps_used": self._used}

    def _read_answer(self) -> Any:
        """The task's reading: of the whole state, if it has `read_state`; else of
        the answer fields. Each field is read in reading order, empty cells included."""
        layout: Layout = self._layout
        read_state = getattr(self.task, "read_state", None)
        names = layout.fields if read_state is not None else layout.answer_fields
        fields = {
            name: bytes(self._world.read(x, y) for x, y in layout.fields[name]) for name in names
        }
        if read_state is None:
            return self.task.read_answer(fields)
        state = State(fields=fields, cells=self._world.cells(), body=self._body, arm=self._arm)
        return read_state(state)

    def _checked(self, actions: Mapping[str, Any]) -> Mapping[str, Any]:
        """The student's action, checked before anything changes."""
        if not isinstance(actions, Mapping) or set(actions) != {AGENT}:
            raise ValueError(
                f"a step's actions are keyed by agent id, and the only agent is {AGENT!r}; "
                f"got {actions!r}"
            )
        action = actions[AGENT]
        if not isinstance(action, Mapping) or "type" not in action:
            raise ValueError(f"an action is a mapping with a 'type'; got {action!r}")
        kind = action["type"]
        if kind not in _ARGUMENTS:
            known = ", ".join(_ARGUMENTS)
            raise ValueError(f"unknown action type {kind!r}; the types are {known}")
        given = sorted(set(action) - {"type", "utterance"})
        if given != sorted(_ARGUMENTS[kind]):
            wanted = " and ".join(_ARGUMENTS[kind]) or "nothing"
            raise ValueError(f"{kind} takes {wanted}; got {' and '.join(given) or 'nothing'}")
        if kind in ("move_body", "move_arm"):
            self._check_move(kind, action["dx"], action["dy"])
        elif kind == "write" and not (_whole(action["symbol"]) and 0 <= action["symbol"] < EMPTY):
            raise ValueError(f"Write takes an ASCII symbol, 0-127; got {action['symbol']!r}")
        elif kind == "noop" and not self.settings.noop:
            raise ValueError("NoOp is off for this environment (noop: false)")
        elif kind == "submit" and self.settings.end == "correct":
            raise ValueError(
                "Submit is not available under end: correct, which ends on a correct answer"
            )
        if "utterance" in action:
            self._check_utterance(action["utterance"])
        return action

    def _check_move(self, kind: str, dx: Any, dy: Any) -> None:
        if not (_whole(dx) and _whole(dy)):
            raise ValueError(f"{kind} takes whole-number offsets; got dx={dx!r}, dy={dy!r}")
        if kind == "move_body" and max(abs(dx), abs(dy)) != 1:
            raise ValueError(f"MoveBody goes to one of the 8 neighbours; got dx={dx}, dy={dy}")
        h_x, h_y = self._observer.h_x, self._observer.h_y
        if kind == "move_arm" and (abs(dx) > h_x or abs(dy) > h_y):
            raise ValueError(
                f"MoveArm goes to a visible cell, at most {h_x} across and {h_y} up or down from "
                f"the body; got dx={dx}, dy={dy}"
            )

    def _check_utterance(self, utterance: Any) -> None:
        length = self.settings.max_utterance_length
        if length is None:
            raise ValueError("utterances are off under U0, so an action can't carry one")
        if not isinstance(utterance, str) or not utterance.isascii():
            raise ValueError(f"an utterance is ASCII text; got {utterance!r}")
        if len(utterance) > length:
            raise ValueError(
                f"an utterance has at most L_u = {length} characters; got {len(utterance)}, "
                "longer than that"
            )

    def _require_episode(self) -> None:
        if not self._started:
            raise RuntimeError("reset the workspace before using it")


def _whole(value: Any) -> bool:
    """Whether `value` is an integer, NumPy's included, and not a bool."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _steps_allowed(step_limit: Mapping[str, int | float], task: WorkspaceTask, inputs: Any) -> int:
    """The steps a step-limit rule allows for one problem, computed exactly."""
    if "steps" in step_limit:
        return int(step_limit["steps"])
    plus = _exact(step_limit.get("plus", 0))
    if "per_size" in step_limit:
        total = _exact(step_limit["per_size"]) * task.size(inputs) + plus
    else:
        total = _exact(step_limit["times_teacher_steps"]) * _t_teach(inputs) + plus
    steps = math.ceil(total)
    if steps < 1:
        raise ValueError(
            f"the step limit works out at {steps} steps for these inputs; it must be 1 or more"
        )
    return steps


def _exact(number: int | float) -> Fraction:
    """`number` as the decimal it was written as: 1.1 is exactly 11/10, not the nearest float."""
    return Fraction(str(number))


def _t_teach(inputs: Any) -> int:
    if not isinstance(inputs, Mapping) or "t_teach" not in inputs:
        raise ValueError(
            "a times_teacher_steps step limit needs T_teach in the instance's inputs, as t_teach"
        )
    t_teach = inputs["t_teach"]
    if not _whole(t_teach) or t_teach < 1:
        raise ValueError(f"t_teach must be a whole number of steps, 1 or more; got {t_teach!r}")
    return int(t_teach)
