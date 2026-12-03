"""The teacher's body moves, counted directly.

The paper's table of body movement in the teacher's demonstrations of addition and subtraction
gives, by L and view, the opening walk and the later moves. This is a direct count of them: each
problem is demonstrated under each view (without utterances, so every step is an action), and its
actions give

- the **opening walk**: the body moves before the first other workspace action (utterance-only
  steps aside), the walk right until the end of the operand row comes into view;
- the **later moves**: every body move after it;
- the **arm's x-offsets**: the least and greatest dx of its MoveArm actions, each an offset from
  the body (None with no MoveArm);
- the **symbol's offset** once the walk ends: minus the walk's summed dx, since the operation's
  symbol and the body both start at x = 0.

    count(Path("data"), Path("data/specifications/baseline.yaml"))
    # {operation: {view: {L: {"walks": [5], "later": [1, 3], "arm": [-4, 4], "symbol": [-5],
    #                         "problems": n}}}}

`moves` counts the shortest problems and every problem of the baseline's part, `baseline/`: its
validation set and test sets (L = 1 to 8: 3,465 addition and 1,980 subtraction problems). L = 9
to 12 are only in the holdouts, which this never opens: `count` adds fresh problems there
(`fresh_problems`), 20 at each length pair of the specification's holdout range, drawn from seeds
named `moves/<operation>/<pair>/<k>`, a problem that any part's `reserved.txt` holds dropped for
the next seed. Of the holdouts, only `reserved.txt` is read.
"""

import asyncio
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ssap_arithmetic.data.membership import reserved
from ssap_arithmetic.data.plan import Plan, cell_label, derived, unreserved_problems
from ssap_arithmetic.data.verify import stored_items
from ssap_arithmetic.study.sets.expand import expand, load_specification
from ssap_arithmetic.tasks import load_task
from ssap_arithmetic.teachers import demonstrate

__all__ = [
    "VIEWS",
    "body_moves",
    "count",
    "fresh_problems",
    "moves",
    "problem_counts",
    "problem_moves",
    "table",
    "trajectory_counts",
]

VIEWS = ("5x5", "9x9", "13x13")
OPERATIONS = ("addition", "subtraction")
FRESH = 20  # fresh problems at each holdout pair, as the uniform samples' 20
HOLDOUT = "holdout"  # the specification's collection beyond the test sets
MOVE = "move_body"
ARM = "move_arm"
UTTERANCE_ONLY = "noop"


def body_moves(actions: Sequence[str]) -> tuple[int, int]:
    """(opening walk, later moves) of a trajectory's action types."""
    workspace = [action for action in actions if action != UTTERANCE_ONLY]
    walk = 0
    while walk < len(workspace) and workspace[walk] == MOVE:
        walk += 1
    return walk, sum(action == MOVE for action in workspace[walk:])


def trajectory_counts(actions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """A trajectory's opening walk, later moves, the arm's least and greatest x-offset (None
    without a MoveArm) and the symbol's x-offset after the walk."""
    walk, later = body_moves([action["type"] for action in actions])
    workspace = [action for action in actions if action["type"] != UTTERANCE_ONLY]
    arm = [action["dx"] for action in workspace if action["type"] == ARM]
    return {
        "walk": walk,
        "later": later,
        "arm": (min(arm), max(arm)) if arm else None,
        "symbol": -sum(action["dx"] for action in workspace[:walk]),
    }


def problem_counts(
    task: Any,
    environment: Mapping[str, Any],
    teacher: Mapping[str, Any],
    inputs: Any,
    runner: asyncio.Runner | None = None,
) -> dict[str, Any]:
    """`trajectory_counts` of the teacher's demonstration of one problem."""
    record = demonstrate(task, environment, teacher, inputs, record_id="moves", runner=runner)
    # A demonstration's every step executes the teacher's action, as the student's.
    return trajectory_counts([(step.executed_actions or {})["student"] for step in record.steps])


def problem_moves(
    task: Any, environment: Mapping[str, Any], teacher: Mapping[str, Any], inputs: Any
) -> tuple[int, int]:
    """(opening walk, later moves) of the teacher's demonstration of one problem."""
    counted = problem_counts(task, environment, teacher, inputs)
    return counted["walk"], counted["later"]


def moves(
    root: Path, specification: Path, *, views: Sequence[str] = VIEWS
) -> dict[str, dict[str, dict[int, dict[str, Any]]]]:
    """By operation (addition and subtraction), view and L, over every problem of baseline/ and
    the shortest problems: the opening walks found, the least and greatest later moves, the least
    and greatest arm x-offsets, the symbol offsets found and the problems."""
    spec = load_specification(specification)
    plan = expand(spec)
    found: dict[str, dict[str, dict[int, dict[str, Any]]]] = {}
    for operation in OPERATIONS:
        task = load_task(plan.tasks[operation])
        stored = stored_items(Path(root) / "baseline" / operation)
        problems = [d.instance for drawn in stored.values() for d in drawn]
        for cells in (plan.unreserved[operation][name] for name in spec["unreserved"]):
            problems += [i for params in cells for i in unreserved_problems(task, params)]
        found[operation] = _by_view(task, plan, problems, views)
    return found


def fresh_problems(
    root: Path, plan: Plan, operation: str, pairs: Sequence[tuple[int, int]]
) -> list[Any]:
    """`FRESH` problems of `operation` at each length pair, from seeds named by the operation,
    the pair and a count; one whose problem key any part's reserved.txt under `root` holds is
    dropped and the next seed drawn."""
    task = load_task(plan.tasks[operation])
    held = reserved(*sorted(Path(root).glob("*/reserved.txt")))
    found = []
    for pair in pairs:
        label, k, kept = cell_label({"lengths": pair}), 0, 0
        while kept < FRESH:
            seed = derived(plan.seed, f"moves/{operation}/{label}/{k}")
            problem = task.generate(params={"lengths": pair}, seed=seed)
            k += 1
            if problem.problem_key not in held:
                found.append(problem)
                kept += 1
    return found


def count(
    root: Path, specification: Path, *, views: Sequence[str] = VIEWS
) -> dict[str, dict[str, dict[int, dict[str, Any]]]]:
    """`moves`, with the fresh problems at the specification's holdout range added: by
    operation, view and L, from L = 1 to the holdout's largest."""
    found = moves(root, specification, views=views)
    plan = expand(load_specification(specification))
    for operation in OPERATIONS:
        task = load_task(plan.tasks[operation])
        problems = fresh_problems(root, plan, operation, _extension_pairs(plan, operation))
        for view, by_length in _by_view(task, plan, problems, views).items():
            merged = {**found[operation][view], **by_length}
            found[operation][view] = dict(sorted(merged.items()))
    return found


def _extension_pairs(plan: Plan, operation: str) -> list[tuple[int, int]]:
    """The length pairs of the holdout's uniform cells, those the task can draw at: read from the
    plan the specification expands to, not from the holdout's store."""
    holdout = next(c for c in plan.collections[operation] if c.name == HOLDOUT)
    uniform = next(g for g in holdout.groups if g.name == "uniform")
    return [(cell.params["lengths"][0], cell.params["lengths"][1]) for cell in uniform.cells]


def _by_view(
    task: Any, plan: Plan, problems: Sequence[Any], views: Sequence[str]
) -> dict[str, dict[int, dict[str, Any]]]:
    found = {}
    for view in views:
        environment = {**plan.conditions[f"{view} U0"], "step_limit": dict(plan.pass_budget)}
        by_length: dict[int, list[dict[str, Any]]] = {}
        with asyncio.Runner() as runner:  # one loop for the batch
            for problem in problems:
                length = max(len(str(problem.inputs["a"])), len(str(problem.inputs["b"])))
                counted = problem_counts(task, environment, plan.teacher, problem.inputs, runner)
                by_length.setdefault(length, []).append(counted)
        found[view] = {length: _summary(counted) for length, counted in sorted(by_length.items())}
    return found


def _summary(counted: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    later = [each["later"] for each in counted]
    arms = [each["arm"] for each in counted if each["arm"] is not None]
    return {
        "walks": sorted({each["walk"] for each in counted}),
        "later": [min(later), max(later)],
        "arm": [min(low for low, _ in arms), max(high for _, high in arms)] if arms else None,
        "symbol": sorted({each["symbol"] for each in counted}),
        "problems": len(counted),
    }


def table(found: Mapping[str, Mapping[str, Mapping[int, Mapping[str, Any]]]]) -> str:
    """The counts as the paper's table reads: by operation and L, each view's opening walk,
    later moves, arm x-offsets and symbol offset."""
    lines = []
    for operation, by_view in found.items():
        views = list(by_view)
        columns = ", ".join(f"{v} walk, {v} later, {v} arm, {v} symbol" for v in views)
        lines.append(f"{operation}: L, row width, {columns}")
        for length in sorted({length for by_length in by_view.values() for length in by_length}):
            cells = []
            for view in views:
                entry = by_view[view].get(length)
                if entry is None:
                    cells += ["-"] * 4
                    continue
                arm = entry["arm"]
                cells += [
                    "/".join(map(str, entry["walks"])),
                    _span(entry["later"]),
                    "-" if arm is None else _span(arm),
                    "/".join(map(str, entry["symbol"])),
                ]
            lines.append(f"  {length}, {length + 2}, " + ", ".join(cells))
    return "\n".join(lines)


def _span(pair: Sequence[int]) -> str:
    low, high = pair
    return str(low) if low == high else f"{low} to {high}"
