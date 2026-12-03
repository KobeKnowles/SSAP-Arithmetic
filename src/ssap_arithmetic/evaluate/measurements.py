"""The paper's measurements.

Each measurement is a function of SSAPling's `Trial`, registered in SSAPling's `measurements` when
this module is imported. They read the workspace's end report (`end_report`, the last step's
`info["end"]`), the record's actions and worlds, the instance's inputs and descriptors, and the
task's `score`, `agreement` and `canonical` (evaluate/contracts.py), so nothing here names a task.

| Name | Value for one problem |
| --- | --- |
| exact | the task's score of the end report: 1 when the answer read at Submit is the reference |
| submitted | 1 when the last action was Submit |
| malformed, truncated | 1 when the end report's outcome is malformed, or the step limit ran out |
| non_canonical | 1 for a correct answer the task says isn't in canonical form |
| steps | T_exec: the steps used, NoOps and the Submit included |
| steps_before_submit | the same less the Submit, when there was one |
| steps_noop | the NoOps among the steps |
| opening_walk, later_moves | the body's moves before the first other action, and after |
| arm_dx_min, arm_dx_max | the MoveArm actions' least and greatest x-offset (none without) |
| agreement | m / n, by the paper's rule, right or wrong |
| <m>_if_correct | steps, steps_before_submit, steps_noop and agreement, when exact is 1 |
| agreement_if_incorrect | agreement, when exact is 0 |
| t_teach | the item's T_teach under the condition loaded (its `t_teach` input), right or wrong |
| efficiency_if_correct | T_exec / T_teach, `steps` over `t_teach`, when exact is 1 |
| retained | exact, for one of the shortest problems presented before (`presentations` >= 1) |

A conditional measurement of the other case is unavailable, which SSAPling never counts as 0, so
the mean of `steps_if_correct` is over correct problems alone, undefined when nothing is
correct. Which steps measurement counts as T_exec is the one the settings name, never a rule
here. So too `t_teach` for an item with none, and `retained` for an item never presented:
retention's mean is over the presented subset alone, its size the summary's `contributed`. The
mean of `efficiency_if_correct` is the efficiency, T_exec / T_teach, over correct problems
alone; it is unavailable for an item with no T_teach too.

An attempt with no end report fails every measurement, rather than giving unavailable:
unavailable means only the other case of a conditional one. One of the shortest problems loaded
without the exposure record (no `presentations` descriptor) fails `retained`, so a retention
figure is never made from unmarked items.
"""

from collections.abc import Callable, Mapping
from typing import Any

from ssapling.data import Record
from ssapling.evaluate import MeasuredValue, Trial, measurements
from ssapling.tasks import Score

from ssap_arithmetic.environments import AGENT, worlds

from .contracts import AssessedTask

__all__ = ["MEASUREMENTS", "end_report", "final_fields"]


def end_report(record: Record) -> Mapping[str, Any] | None:
    """The workspace's end report, the last step's `info["end"]`: the end rule, the outcome
    (correct, wrong, malformed or truncated), the answer and the steps used. None if the episode
    never ended. It is the outcome the workspace assessment scores."""
    last = record.steps[-1].transition if record.steps else None
    report: Mapping[str, Any] | None = None if last is None else last.info.get("end")
    return report


def final_fields(record: Record) -> dict[str, bytes]:
    """The answer fields in the record's final workspace, each field's cells in reading order,
    empty cells included: what the workspace reads at Submit. The record must be live or full."""
    world = worlds(record)[-1]
    reset = record.header.reset
    assert reset is not None  # worlds() has checked the record is live or full
    fields = reset.info["fields"]
    return {
        name: bytes(world.read(x, y) for x, y in fields[name])
        for name in reset.info["answer_fields"]
    }


# The measurements


def exact(trial: Trial) -> Score:
    """1 when the answer read at the end is the reference, else 0: the task's exact score of the
    end report. It never goes through the criteria."""
    task: AssessedTask = trial.task
    return task.score(trial.instance, _end(trial))


def submitted(trial: Trial) -> int:
    """1 when the attempt's last action was Submit."""
    _end(trial)
    return int(_actions(trial.record)[-1]["type"] == "submit")


def malformed(trial: Trial) -> int:
    """1 when the answer read at Submit was malformed."""
    return int(_end(trial)["outcome"] == "malformed")


def truncated(trial: Trial) -> int:
    """1 when the step limit ran out before the attempt ended."""
    return int(_end(trial)["outcome"] == "truncated")


def non_canonical(trial: Trial) -> int:
    """1 for a correct answer whose written form the task says isn't canonical, read from the
    answer fields of the final workspace; 0 for every other ended attempt."""
    if not _correct(trial):
        return 0
    task: AssessedTask = trial.task
    return int(not task.canonical(final_fields(trial.record)))


def steps(trial: Trial) -> int:
    """The steps the attempt used, NoOps and the Submit included: if truncated, the step limit."""
    used: int = _end(trial)["steps_used"]
    return used


def steps_before_submit(trial: Trial) -> int:
    """`steps` less the Submit, when the attempt submitted."""
    return steps(trial) - submitted(trial)


def steps_noop(trial: Trial) -> int:
    """The NoOps among the attempt's steps."""
    _end(trial)
    return sum(action["type"] == "noop" for action in _actions(trial.record))


def opening_walk(trial: Trial) -> int:
    """The body's opening walk: its moves before the attempt's first other workspace action,
    NoOps aside."""
    return _walked(_workspace(trial.record))[0]


def later_moves(trial: Trial) -> int:
    """The body's moves after its opening walk."""
    return _walked(_workspace(trial.record))[1]


def arm_dx_min(trial: Trial) -> int | MeasuredValue:
    """The least x-offset from the body of the attempt's MoveArm actions; unavailable without
    one."""
    offsets = _arm_offsets(trial.record)
    return min(offsets) if offsets else MeasuredValue.unavailable("the attempt made no MoveArm")


def arm_dx_max(trial: Trial) -> int | MeasuredValue:
    """The greatest x-offset from the body of the attempt's MoveArm actions; unavailable
    without one."""
    offsets = _arm_offsets(trial.record)
    return max(offsets) if offsets else MeasuredValue.unavailable("the attempt made no MoveArm")


def agreement(trial: Trial) -> float:
    """rho = m / n: the task's checkpoints matched over the record's worlds, over all of them, by
    the paper's rule, for every ended attempt, right or wrong."""
    _end(trial)
    task: AssessedTask = trial.task
    matched, total = task.agreement(trial.instance.inputs, trial.record)
    return matched / total


def t_teach(trial: Trial) -> int | MeasuredValue:
    """The item's T_teach under the condition it was loaded for, the number its step limit
    came from, for every ended attempt; unavailable for an item with none, never 0."""
    _end(trial)
    if "t_teach" not in trial.instance.inputs:
        return MeasuredValue.unavailable("the item has no T_teach")
    value: int = trial.instance.inputs["t_teach"]
    return value


def efficiency(trial: Trial) -> float | MeasuredValue:
    """T_exec / T_teach: `steps` over `t_teach`, both counting the Submit and the NoOps;
    unavailable for an item with no T_teach."""
    teach = t_teach(trial)
    if isinstance(teach, MeasuredValue):
        return teach
    return steps(trial) / teach


def retained(trial: Trial) -> Score | MeasuredValue:
    """`exact`, for one of the shortest problems presented before (its `presentations`
    descriptor is 1 or more); unavailable for one never presented. An item without the
    descriptor fails."""
    if "presentations" not in trial.instance.descriptors:
        raise ValueError(
            "the item has no 'presentations' descriptor: load the shortest problems with "
            "presented= (the exposure record's counts) to measure retention"
        )
    _end(trial)
    if trial.instance.descriptors["presentations"] < 1:
        return MeasuredValue.unavailable("the item was never presented")
    return exact(trial)


def only_if(correct: bool, measure: Callable[[Trial], Any]) -> Callable[[Trial], Any]:
    """`measure`, for an attempt whose exact is 1 (`correct`) or 0 (not `correct`); unavailable
    for the other case."""

    def conditional(trial: Trial) -> Any:
        if _correct(trial) != correct:
            return MeasuredValue.unavailable(
                "the attempt is incorrect" if correct else "the attempt is correct"
            )
        return measure(trial)

    return conditional


MEASUREMENTS: dict[str, Callable[[Trial], Any]] = {
    "exact": exact,
    "submitted": submitted,
    "malformed": malformed,
    "truncated": truncated,
    "non_canonical": non_canonical,
    "steps": steps,
    "steps_before_submit": steps_before_submit,
    "steps_noop": steps_noop,
    "agreement": agreement,
    "steps_if_correct": only_if(True, steps),
    "steps_before_submit_if_correct": only_if(True, steps_before_submit),
    "steps_noop_if_correct": only_if(True, steps_noop),
    "agreement_if_correct": only_if(True, agreement),
    "agreement_if_incorrect": only_if(False, agreement),
    "t_teach": t_teach,
    "efficiency_if_correct": only_if(True, efficiency),
    "retained": retained,
    "opening_walk": opening_walk,
    "later_moves": later_moves,
    "arm_dx_min": arm_dx_min,
    "arm_dx_max": arm_dx_max,
}
"""Every measurement here, by the name it is registered under."""

for _name, _measure in MEASUREMENTS.items():
    measurements.register(_name, _measure)


# Helpers


def _end(trial: Trial) -> Mapping[str, Any]:
    """The attempt's end report; an attempt with none has nothing to measure."""
    report = end_report(trial.record)
    if report is None:
        raise ValueError("the attempt has no end report, so there is nothing to measure")
    return report


def _correct(trial: Trial) -> bool:
    return bool(exact(trial).value == 1)


def _actions(record: Record) -> list[Mapping[str, Any]]:
    """The student's executed actions, in order."""
    return [(step.executed_actions or {})[AGENT] for step in record.steps]


def _workspace(record: Record) -> list[Mapping[str, Any]]:
    """The student's executed actions, NoOps (utterance-only steps) left out."""
    return [action for action in _actions(record) if action["type"] != "noop"]


def _walked(actions: list[Mapping[str, Any]]) -> tuple[int, int]:
    """(the opening walk, the body's moves after it) of workspace actions."""
    walk = 0
    while walk < len(actions) and actions[walk]["type"] == "move_body":
        walk += 1
    return walk, sum(action["type"] == "move_body" for action in actions[walk:])


def _arm_offsets(record: Record) -> list[int]:
    return [int(a["dx"]) for a in _workspace(record) if a["type"] == "move_arm"]
