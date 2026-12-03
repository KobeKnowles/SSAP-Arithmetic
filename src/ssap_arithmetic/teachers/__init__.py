"""Procedures and their tree, sub-goals, the motion compiler, knowledge models, utterance templates,
the procedural teacher and teacher checks.

Not its responsibility: where the teacher sits (the wrapper), or learning.

May import: environments and tasks.
"""

from .checks import (
    CHECKS,
    Demonstration,
    Moment,
    Result,
    TeacherCheckSettings,
    TeacherSubject,
    Where,
    answers,
    context,
    observability,
    problem_in_view,
    recovery,
    render_trajectory,
    semantic_writes,
    subject_from,
    t_teach,
    utterances,
)
from .contracts import TeachingTask
from .demonstrate import TeacherModel, demonstrate
from .procedure import Field, P, run_procedure
from .settings import TeacherSettings
from .teacher import Placeholder, ProceduralTeacher, TeacherStep
from .types import Call, Pending, Place, Read, SemanticStep, Subgoal, Tree

__all__ = [
    "CHECKS",
    "Call",
    "Demonstration",
    "Field",
    "Moment",
    "P",
    "Pending",
    "Place",
    "Placeholder",
    "ProceduralTeacher",
    "Read",
    "Result",
    "SemanticStep",
    "Subgoal",
    "TeacherCheckSettings",
    "TeacherModel",
    "TeacherSettings",
    "TeacherStep",
    "TeacherSubject",
    "TeachingTask",
    "Tree",
    "Where",
    "answers",
    "context",
    "demonstrate",
    "observability",
    "problem_in_view",
    "recovery",
    "render_trajectory",
    "run_procedure",
    "semantic_writes",
    "subject_from",
    "t_teach",
    "utterances",
]
