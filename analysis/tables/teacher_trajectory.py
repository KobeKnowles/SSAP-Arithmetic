"""The paper's table of the teacher's demonstration of 47+5, and the walk its caption describes,
from running the teacher: each step's utterance and action.

- 47+5 with utterances under the 9x9 view, each step marked by whether the demonstration without
  utterances keeps its action (the steps without utterances are matched in order);
- 47+5 without utterances under the 9x9 view;
- 123456+789 with utterances under the 5x5 view, whose opening walk the caption gives.

The conditions, the step limit and the teacher's settings are the baseline's sets'
specification's (data/specifications/baseline.yaml), as in the training runs.
"""

from pathlib import Path
from typing import Any

from analysis.common import write_table
from ssap_arithmetic.study.sets.expand import expand, load_specification
from ssap_arithmetic.tasks import load_task
from ssap_arithmetic.teachers import demonstrate
from ssap_arithmetic.teachers.utterances import DIRECTIONS

LABEL = "teacher-trajectory"
SPECIFICATION = Path("data/specifications/baseline.yaml")
HEADER = ["Problem", "View", "Utterances", "Step", "Utterance", "Action", "Kept without utterances"]
SHOWN = (  # the problems shown: a, b, the view, with utterances
    (47, 5, "9x9", "U1"),
    (47, 5, "9x9", "U0"),
    (123456, 789, "5x5", "U1"),
)


def action(executed: dict[str, Any]) -> str:
    """An action as the paper writes it, such as MoveArm(2,-2) or Write(2)."""
    kind = executed["type"]
    if kind == "move_arm":
        return f"MoveArm({executed['dx']},{executed['dy']})"
    if kind == "move_body":
        return f"MoveBody({DIRECTIONS[executed['dx'], executed['dy']]})"
    if kind == "write":
        return f"Write({chr(executed['symbol'])})"
    return {"noop": "NoOp", "submit": "Submit", "erase": "Erase"}[kind]


def steps(a: int, b: int, view: str, utterances: str) -> list[dict[str, Any]]:
    """The teacher's demonstration of a + b: each step's executed action, its utterance in it."""
    plan = expand(load_specification(SPECIFICATION))
    environment = {**plan.conditions[f"{view} {utterances}"], "step_limit": dict(plan.pass_budget)}
    task = load_task(plan.tasks["addition"])
    record = demonstrate(task, environment, plan.teacher, {"a": a, "b": b}, record_id=f"{a}+{b}")
    # A demonstration's every step executes the teacher's action, as the student's.
    return [dict((step.executed_actions or {})["student"]) for step in record.steps]


def main() -> None:
    shown = {
        (a, b, view, utterances): steps(a, b, view, utterances) for a, b, view, utterances in SHOWN
    }
    rows = []
    for (a, b, view, utterances), made in shown.items():
        without = shown.get((a, b, view, "U0")) if utterances == "U1" else None
        matched = 0
        for number, executed in enumerate(made, start=1):
            kept = None
            if without is not None:
                plain = {key: value for key, value in executed.items() if key != "utterance"}
                kept = "yes" if matched < len(without) and plain == without[matched] else "no"
                matched += kept == "yes"
            rows.append(
                [
                    f"{a}+{b}",
                    view,
                    "with" if utterances == "U1" else "without",
                    number,
                    executed.get("utterance", ""),
                    action(executed),
                    kept,
                ]
            )
    write_table(LABEL, HEADER, rows)


if __name__ == "__main__":
    main()
