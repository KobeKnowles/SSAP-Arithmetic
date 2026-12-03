"""Demonstrations: teacher-only rollouts through the workspace.

The teacher is the participant's model (SSAPling's `participant` placement), so a demonstration
runs through SSAPling's own loop and its record is an ordinary one, which `keep`, `replay` and
`frames` all take. Each step's `about` goes into the record as the model's own diagnostics.
T_teach for a problem and condition is the demonstration's number of steps.

Perturbations replace chosen steps' actions with given ones, so recovery can be tested and
checked through the same loop: the teacher then works out from the world what to undo.

Storing demonstrations in shards, and generating them live in worker processes, is data's work
(data/demonstrations.py).
"""

import asyncio
import json
from collections.abc import Mapping
from typing import Any

from ssapling.data import Record, Store
from ssapling.interaction import run_episode
from ssapling.tasks import Instance

from ssap_arithmetic.environments import WorkspaceEnvironment, WorkspaceSettings

from .contracts import TeachingTask
from .settings import TeacherSettings
from .teacher import ProceduralTeacher


class TeacherModel:
    """A teacher as a SSAPling model: each action is the teacher's next step on the frame of the
    workspace it acts in, and its diagnostics are that step's `about`.

    With `perturbations`, a mapping from step index (from 0) to action, those steps take that
    action instead, without asking the teacher; their diagnostics are empty.
    """

    def __init__(
        self,
        teacher: ProceduralTeacher,
        env: WorkspaceEnvironment,
        perturbations: Mapping[int, Mapping[str, Any]] | None = None,
    ) -> None:
        self.teacher = teacher
        self.env = env
        self.perturbations = dict(perturbations or {})
        self._about: Mapping[str, Any] = {}
        self._steps = 0

    def act(self, observations: Any) -> Any:
        index, self._steps = self._steps, self._steps + 1
        if index in self.perturbations:
            self._about = {}
            return dict(self.perturbations[index])
        step = self.teacher.next_step(self.env.render(), self.env.settings)
        self._about = step.about
        return dict(step.action)

    def diagnostics(self) -> dict[str, Any]:
        return dict(self._about)


def demonstrate(
    task: TeachingTask,
    environment: WorkspaceSettings | Mapping[str, Any],
    settings: TeacherSettings | Mapping[str, Any] | None,
    inputs: Any,
    *,
    record_id: str,
    store: Store | None = None,
    perturbations: Mapping[int, Mapping[str, Any]] | None = None,
    teacher: ProceduralTeacher | None = None,
    runner: asyncio.Runner | None = None,
) -> Record:
    """The teacher's demonstration of the problem given by `inputs`, as a record.

    Args:
        task: The task, with its procedure and templates.
        environment: The workspace settings: the view, the step limit, U0 or U1, L_u and NoOp.
        settings: The teacher's settings.
        inputs: The problem's inputs, as an instance holds them.
        record_id: The record's id.
        store: Optional. Where the record is written, step by step.
        perturbations: Optional. Step indices (from 0) whose action replaces the teacher's.
        teacher: Optional. The teacher to use instead of a `ProceduralTeacher` of `task` and
            `settings`; the teacher checks pass their subject's.
        runner: Optional. The event loop to run on, kept across a batch's demonstrations; without
            it, each demonstration makes and closes its own (`asyncio.run`). On Windows each loop
            makes a socket pair whose `accept` can hang under load, so a batch keeps one.
    """
    env = WorkspaceEnvironment(environment, task)
    if teacher is None:
        teacher = ProceduralTeacher(task, settings)
    teacher.reset(inputs)
    instance = Instance(id=json.dumps(inputs, sort_keys=True, separators=(",", ":")), inputs=inputs)
    episode = run_episode(
        env,
        TeacherModel(teacher, env, perturbations),
        instance,
        record_id=record_id,
        store=store,
        teacher_placement="participant",
    )
    return asyncio.run(episode) if runner is None else runner.run(episode)
