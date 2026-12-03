"""The workspace assessment: the one way every test and every validation is run.

It wraps SSAPling's `StandardAssessment`, registered in SSAPling's `assessments` as "workspace":

    assessment = assessments.create(
        "workspace",
        {"collections": ["in-range"], "measurements": ["exact", "steps"],
         "aggregations": {...}, "step_limit": {"times_teacher_steps": 1.5}, "lanes": 32},
        collections=load(root, "baseline", "addition", task, "5x5 U1", ...), task=task,
    )
    results = await assessment.run(model, run_id="assess-1", seed=7)

- **The workspace comes from the collections**: each of the `lanes` workspaces has the settings
  of the condition the collections were loaded for (`Loaded.workspace`), with the assessment's
  step limit. A step limit from another condition's T_teach (the teacher's steps) would truncate
  attempts through no fault of the model's, so the condition is never given separately.
- **Each item is attempted alone**, with no teacher and no learning operation, and SSAPling's
  loop tells the model it is being evaluated. The step limit alone ends an attempt that never
  submits: there is no other limit, end rule or teacher to set.
- **The outcome is the workspace's end report** (`measurements.end_report`): SSAPling's default,
  the final observation, holds no answer.
- **Lanes** run at once, sharing the model, and give the same instance results, in the
  collections' order, as one lane (SSAPling's own guarantee).
- **Every declared grouping is reported**: an assessment whose aggregations don't group by a
  grouping one of its collections declares (`Loaded.groupings`, the manifest's report) is
  refused when it is made, naming the collection and the grouping. Some aggregation must have
  that `group_by`; which measurements each grouping covers is the settings' business.
- **Every result says how it was made**. Beside SSAPling's seed, teacher, lanes and model
  information, its provenance holds the workspace assessment's own settings (in place of the
  standard assessment's, which it fixes), and adds:

      "collections": {"names": ["in-range"], "store": "baseline/addition",
                      "condition": "5x5 U1", "manifest": "<sha256 of baseline/manifest.json>"},
      "workspace": {"fov": [2, 2], "utterances": "U1", "noop": True,
                    "max_utterance_length": 14, "step_limit": {"times_teacher_steps": 1.5}},
      "timestamp": "<ISO 8601, to the second>",      # UTC, when the run finished
"""

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from ssapling.core import setting, settings_to_dict, validate_settings
from ssapling.data import Store
from ssapling.evaluate import (
    AggregationSettings,
    AssessmentResults,
    StandardAssessment,
    assessments,
)

from ssap_arithmetic.data.collections import Loaded
from ssap_arithmetic.environments import WorkspaceEnvironment

from .contracts import AssessedTask
from .measurements import end_report

__all__ = ["WorkspaceAssessment", "WorkspaceAssessmentSettings"]


@dataclass(frozen=True)
class WorkspaceAssessmentSettings:
    """Settings for the workspace assessment."""

    collections: list[str] = setting(
        min_length=1, description="The collections assessed, served for evaluation."
    )
    measurements: list[str] = setting(
        min_length=1, description="The registered measurements taken of each item."
    )
    step_limit: dict[str, int | float] = setting(
        description=(
            "The workspace step limit each item is attempted under, such as "
            "{times_teacher_steps: 1.5}."
        )
    )
    aggregations: dict[str, AggregationSettings] = setting(
        default_factory=dict,
        description="The summaries to compute, keyed by name: SSAPling's aggregations.",
    )
    lanes: int = setting(1, ge=1, description="How many workspaces attempt items at once.")


class WorkspaceAssessment:
    """Runs a model over loaded collections, each item alone in a workspace of their condition.

    Args:
        config: The settings.
        collections: The collections, loaded for one condition (`data.collections.load`).
        task: The task: its workspace contract, score, agreement and canonical form.
        store: Optional. Where the records are written, in full.

    Raises:
        ConfigError: Invalid settings, or a step limit the workspace refuses.
        UnknownComponentError: A measurement or aggregator that is not registered.
        ValueError: The aggregations leave out a grouping a collection declares.
    """

    Settings = WorkspaceAssessmentSettings

    def __init__(
        self,
        config: WorkspaceAssessmentSettings | Mapping[str, Any],
        *,
        collections: Loaded,
        task: AssessedTask,
        store: Store | None = None,
    ) -> None:
        self.config = validate_settings(WorkspaceAssessmentSettings, config)
        _check_groupings(self.config, collections)
        self._collections = collections
        self._workspace = {**collections.workspace, "step_limit": self.config.step_limit}
        lanes = [WorkspaceEnvironment(self._workspace, task) for _ in range(self.config.lanes)]
        aggregations = self.config.aggregations
        self._standard = StandardAssessment(
            {
                "collections": self.config.collections,
                "measurements": self.config.measurements,
                "aggregations": {name: settings_to_dict(a) for name, a in aggregations.items()},
            },
            collections=collections,
            task=task,
            env=lanes,
            outcome=end_report,
            store=store,
        )

    async def run(
        self,
        model: object,
        *,
        run_id: str,
        seed: int,
        model_info: Mapping[str, Any] | None = None,
    ) -> AssessmentResults:
        """Assess `model` over the collections and return the results (SSAPling's `run`), with
        how they were made in their provenance."""
        results = await self._standard.run(model, run_id=run_id, seed=seed, model_info=model_info)
        loaded = self._collections
        provenance = {
            **results.provenance,
            "settings": settings_to_dict(self.config),
            "collections": {
                "names": list(self.config.collections),
                "store": loaded.store,
                "condition": loaded.condition,
                "manifest": loaded.manifest,
            },
            "workspace": dict(self._workspace),
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        return dataclasses.replace(results, provenance=provenance)


assessments.register("workspace", WorkspaceAssessment)


def _check_groupings(config: WorkspaceAssessmentSettings, collections: Loaded) -> None:
    """Refuse aggregations that leave out a grouping one of the collections declares."""
    grouped = {aggregation.group_by for aggregation in config.aggregations.values()}
    for name in config.collections:
        missing = [g for g in collections.groupings.get(name, ()) if g not in grouped]
        if missing:
            raise ValueError(
                f"the collection {name!r} declares the groupings "
                f"{', '.join(map(repr, missing))}, which no aggregation groups by; every "
                "declared grouping must be reported: add an aggregation "
                "with group_by for each"
            )
