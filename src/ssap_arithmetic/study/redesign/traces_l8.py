"""The trace check at L = 8.

At L = 8 the operand row is wider than the 9x9 view, so the teacher moves its body once during
the calculation (the "Later" column of the paper's table of body movement). This check reads the
agents' own actions on their unsolved problems at L = 8. No test kept a trajectory, so each agent
is run again:

    traces_l8("configs/baseline/launch.yaml")   # the baseline's main agents here
    traces_l8("configs/redesign/launch.yaml")   # the redesign's 5x5 agents here

A launch file's round is its run settings' `part` (`ROUNDS`): `baseline`, whose
main-configuration agents are run again, or `redesign`, whose 5x5 agents are; a launch file with
any other part (the control's) has none. Each entry the per-run records count (`completed` or
`phase_budget`, not invalidated) of its round's configuration (rules.yaml's), on an operation the
redesign's test problems hold, whose output is here and has no folder `trajectories-l8`, is run
again as the 13x13 traces were (`traces_13x13.py`):
- its model rebuilt from the run's `model` document and restored from its last checkpoint, the
  one its test used;
- the redesign's longer-length set loaded under the run's condition for evaluation, logged in the
  run's access log, and cut to its problems at L = 8 (`Loaded.only`);
- the run's longer-length test (assessment.yaml's) run on it with a record store, so each
  problem's trajectory is kept.

**Finished or not at all.** An agent's trajectories, compressed, and its results document are
written in `<outputs>/<id>.trajectories-l8.tmp`, beside the run's folder, and that folder is
renamed to `<outputs>/<id>/trajectories-l8` once both are complete: on the same filesystem, so
the rename is atomic, and outside the run's folder, so nothing reading the run meets a
half-written one. A final folder always means a finished agent. Each attempt first deletes a
temporary folder left by a stopped one, whose trajectories the record store would refuse to write
again. An agent whose final folder exists is skipped, never written over. One `traces-l8` job
runs per launch file at a time: two on the same outputs would delete each other's temporary
folders. The baseline's and the redesign's launch files have separate outputs, so one of each
may run at once.

**The classification**, pure functions over a problem's `Trajectory` (its actions, the workspace
after reset and after each step, and the ones column's x), the teacher's and the agent's, and the
task's named criteria:
- `due_point(teacher, criteria)`: the teacher's first body move after its first `write`, its dx
  and k, the milestones it has matched before it; None, no move due;
- `trace(agent, criteria, final)`: when each milestone was first matched (`criteria.present`,
  milestone by milestone: a later match counts no earlier one), f, the first never matched, t*,
  the first wrong write after milestone f - 1 was first matched (the end when none), the body
  moves after the first `write` as (step, dx), the walk, the net dx before it, and whether it
  ended with a submission (else it reached the step limit). A wrong write is a `write` or
  `erase` that leaves a cell different from `final`, the teacher's final workspace: addition and
  subtraction never erase, so it holds every milestone, and correct work written early is not
  wrong;
- `classify(due, trace, ...)`: a 5x5 agent's problem, (c) when f <= k, else "all reached" when
  f = n + 1, with its end read as a main agent's, else (b) when a move with the teacher's dx
  comes before t*, with f - k, else (a);
- `reading(due, teacher_walk, trace, ...)`: a main agent's problem, its walk against the
  teacher's, its first missed milestone with its column, or, all reached, whether it failed at
  the move or at the submission, and what it did after its last milestone;
- `control(teacher, criteria)`: why the teacher's own demonstration fails the classification,
  or None: it must have a due point, no wrong write, and its first matching move at the due
  point's step.
Steps count from 1; a trajectory of T steps ends at T + 1.

**The report**, after the rerun: `gather` reads each agent's trajectories from its launch file's
outputs (the round as for the rerun: the baseline's main agents, the redesign's 5x5 agents, on
addition and subtraction), leaves out the problems the rerun check found differing, demonstrates
each problem under the agent's condition (from the record's own inputs) and reads it: `classify`
for a 5x5 agent, `reading` for a main agent; it runs the teacher control on every demonstration.
`finish` stops, writing nothing, on a failed control or an agent differing on more than `LIMIT`
of its problems; otherwise it `tabulate`s, by group, operation and run and pooled, and writes
`traces-l8.json` and `traces-l8.md`:

    agents, failed = gather([the baseline's launch file, the redesign's], specification)
    finish(agents, failed, folder)

**The rerun check** compares each problem with the agent's tested attempt on the same problems:
`final-longer-length-redesign` (test-main-agents') for a main agent, `final-longer-length` (the
run's own) for a 5x5 agent. It compares `COMPARED`: solved, submitted, the steps (which count the
Submit, so the step of submission when there was one), teacher agreement, and the malformed,
non-canonical and truncated (step limit reached) flags; a problem the tested result lacks differs
as "missing". The submitted answer itself isn't compared: the tests didn't keep it. The document
`results/final-trajectories-l8`, in the agent's folder, holds the problems rerun, each one's
compared values, the problems that differ and in what, the result read, and the rerun's device
beside the ledger entry's (the device that trained the agent: for a main agent, not necessarily
the one `test-main-agents` ran on, which recorded none; for a run of several sessions, each
one's, the last trained the agent). The folder stays in the run's output, where the report reads
it.
"""

import asyncio
import collections
import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ssapling.core import load_config, load_named, validate_settings
from ssapling.data import RecordStore
from ssapling.evaluate import assessments
from ssapling.train import derive_seed

from ssap_arithmetic.data.access import AccessLog
from ssap_arithmetic.data.collections import load
from ssap_arithmetic.environments.records import worlds
from ssap_arithmetic.environments.symbols import EMPTY
from ssap_arithmetic.evidence.collect import _rename
from ssap_arithmetic.evidence.launchfile import load_launch_file
from ssap_arithmetic.evidence.ledger import entries
from ssap_arithmetic.evidence.rules import load_rules
from ssap_arithmetic.models.checkpoints import MODEL, checkpoints, is_run, model_state, opened
from ssap_arithmetic.study.run import RunSettings, _gpu, _operation, _resources, register_components
from ssap_arithmetic.study.sets.expand import expand, load_specification
from ssap_arithmetic.tasks import load_task
from ssap_arithmetic.tasks.criteria import Criterion, NamedCriterion, present
from ssap_arithmetic.teachers import demonstrate

from .main_agents import PART
from .main_agents import RESULT as SHARED

__all__ = [
    "COMPARED",
    "LENGTH",
    "LIMIT",
    "MISSING",
    "RECORDS",
    "RESULT",
    "TEMPORARY",
    "Trajectory",
    "classify",
    "control",
    "due_point",
    "finish",
    "gather",
    "reading",
    "tabulate",
    "trace",
    "traces_l8",
    "trajectory",
]

RESULT = "final-trajectories-l8"
RECORDS = "trajectories-l8"  # an agent's folder, in the run's output: its trajectories, results
TEMPORARY = f".{RECORDS}.tmp"  # `<id>` and this, beside the run's folder while they are written
LENGTH = 8
LIMIT = 0.05  # a share of differing problems above this stops the report
COMPARED = ("exact", "submitted", "steps", "agreement", "malformed", "non_canonical", "truncated")
MISSING = "missing"
OWN = "final-longer-length"  # a 5x5 agent's test on its own test problems, the redesign's
FINAL = "longer-length"  # the final whose settings and collection it takes
FIVE = "5x5 view"  # the rules' name of the 5x5 view
ROUNDS = {"baseline": ("main", SHARED), PART: (FIVE, OWN)}  # by part: the agents, the result read
RULES = Path("configs/baseline/rules.yaml")
_DONE = ("completed", "phase_budget")  # done; the per-run records count these if valid


def traces_l8(launch_file: str | Path) -> dict[str, Any]:
    """Run each selected agent here again at L = 8 and check it (module docstring):
    {"rerun": [ids, in start order], "differ": {id: (differing, problems)}, "skipped": {id:
    reason}}.

    Raises:
        ConfigError: The launch file or its run settings are malformed.
    """
    launch = load_launch_file(launch_file)
    given = launch.settings
    settings = validate_settings(
        RunSettings, load_config(Path(given)) if isinstance(given, str) else given
    )
    register_components()
    spec = load_config(Path(settings.specification))
    rules = load_rules(RULES)
    name, assessed_as = ROUNDS.get(settings.part, (None, None))
    wanted = rules.levels(name) if name is not None else None
    root = Path(settings.collections)
    manifest = json.loads((root / PART / "manifest.json").read_text(encoding="utf-8"))
    final = load_config(Path(settings.finals[FINAL]))[FINAL]
    made: dict[str, Any] = {"rerun": [], "differ": {}, "skipped": {}}
    for entry in entries(Path(launch.ledger)):
        output = Path(launch.outputs) / entry["id"]
        levels = entry["configuration"]
        ours = wanted is not None and all(levels.get(f) == v for f, v in wanted.items())
        assessed = assessed_as if ours else None
        reason = _skipped(entry, output, assessed, manifest)
        if reason is not None:
            made["skipped"][entry["id"]] = reason
            continue
        assert assessed is not None
        writing = output.parent / f"{output.name}{TEMPORARY}"
        if writing.exists():  # left by a stopped attempt
            shutil.rmtree(writing)
        own = opened(output).load_document(f"results/{assessed}")  # before the rerun's work
        store = RecordStore(writing, compress=True)
        rerun, device = _rerun(entry, output, root, spec, final, store)
        document = _checked(rerun, own, assessed, device, entry)
        store.save_document(f"results/{RESULT}", document)
        _rename(writing, output / RECORDS)  # retried on Windows' passing refusals
        made["rerun"].append(entry["id"])
        made["differ"][entry["id"]] = (len(document["differs"]), len(document["problems"]))
    return made


def _skipped(
    entry: Mapping[str, Any], output: Path, assessed: str | None, manifest: Mapping[str, Any]
) -> str | None:
    """Why an entry isn't run again, or None when it is."""
    if entry["status"] not in _DONE:
        return f"not counted ({entry['status']})"
    if entry["invalidation"] is not None:
        return "invalidated"
    if assessed is None:
        return "not the baseline's main configuration or the redesign's 5x5 view"
    if entry["configuration"]["operation"] not in manifest["tasks"]:
        return "an operation the redesign's test problems don't hold"
    if not is_run(output):
        return "its output isn't here"
    if (output / RECORDS).exists():
        return "run again already"
    return None


def _rerun(
    entry: Mapping[str, Any],
    output: Path,
    root: Path,
    spec: Any,
    given: Mapping[str, Any],
    store: RecordStore,
) -> tuple[dict[str, Any], str]:
    """The entry's agent run again on the redesign's longer-length set at L = 8, each trajectory
    kept in `store` (module docstring); the results and the device."""
    levels = entry["configuration"]
    _, where = _operation(spec, levels["operation"])
    task = load_task(where)
    document = opened(output).load_document(MODEL)
    model = load_named(document["model"], "model")(document["settings"])
    model.restore_state(model_state(output, checkpoints(output)[0]))
    label = (
        f"{levels['operation']} {levels['protocol']} {levels['utterances']} {levels['view']} "
        f"run {entry['run']}: the trajectories at L = {LENGTH}"
    )
    loaded = load(
        root,
        PART,
        task.name,
        task,
        f"{levels['view']} {levels['utterances']}",
        purpose="evaluation",
        log=AccessLog(output / "access.jsonl"),
        label=label,
        collections=given["collections"],
    )
    at_length = loaded.only(lambda drawn: drawn.instance.descriptors["L"] == LENGTH)
    assessment = assessments.create(
        "workspace", given, collections=at_length, task=task, store=store
    )
    seed = derive_seed(entry["seed"], f"assessment-{RESULT}")
    made = asyncio.run(assessment.run(model, run_id=RESULT, seed=seed))
    device = _resources(_gpu(model), 0.0)["device"]
    return {"instances": [_plain(i) for i in made.instances]}, str(device)


def _plain(instance: Any) -> dict[str, Any]:
    """An instance's id and its compared values (None where unavailable)."""
    values = {name: instance.values[name] for name in COMPARED}
    return {
        "instance_id": instance.instance_id,
        "values": {
            name: (measured.value if measured.status == "available" else None)
            for name, measured in values.items()
        },
    }


def _checked(
    rerun: Mapping[str, Any],
    own: Mapping[str, Any],
    assessed: str,
    device: str,
    entry: Mapping[str, Any],
) -> dict[str, Any]:
    """The rerun's document, checked against the tested result `own`."""
    before = {
        i["instance_id"]: {
            name: (i["values"][name]["value"] if i["values"][name]["status"] == "available"
                   else None)
            for name in COMPARED
        }
        for i in own["instances"]
    }  # fmt: skip
    values, differs = {}, {}
    for instance in rerun["instances"]:
        identity, now = instance["instance_id"], instance["values"]
        values[identity] = now
        if identity not in before:
            differs[identity] = [MISSING]
            continue
        changed = [name for name in COMPARED if now[name] != before[identity][name]]
        if changed:
            differs[identity] = changed
    resources = entry.get("resources") or {}
    return {
        "run_id": RESULT,
        "assessed": assessed,
        "device": device,
        "assessed_on": resources.get("device"),
        "problems": list(values),
        "values": values,
        "differs": differs,
    }


# The classification (module docstring)


@dataclass(frozen=True)
class Trajectory:
    """A problem's attempt: the student's executed actions, the workspace after reset and after
    each step ({(x, y): symbol}), and the x of the operands' ones column."""

    actions: tuple[Mapping[str, Any], ...]
    worlds: tuple[Mapping[tuple[int, int], Any], ...]
    ones: int


def trajectory(record: Any) -> Trajectory:
    """A full or live record's trajectory: the student's actions, its workspaces, and the ones
    column, the rightmost x of the layout's operand `a`."""
    fields = record.header.reset.info["fields"]
    return Trajectory(
        actions=tuple((step.executed_actions or {})["student"] for step in record.steps),
        worlds=tuple({(x, y): v for x, y, v in world.cells()} for world in worlds(record)),
        ones=max(x for x, _ in fields["a"]),
    )


def _matched(found: Trajectory, criteria: Sequence[Criterion]) -> dict[int, int]:
    """The step at which each milestone was first matched (0: at reset)."""
    first: dict[int, int] = {}
    for step, world in enumerate(found.worlds):
        for j in present(criteria, world):
            first.setdefault(j, step)
    return first


def _first_write(found: Trajectory) -> int | None:
    return next((t for t, a in enumerate(found.actions, 1) if a["type"] == "write"), None)


def _later(found: Trajectory, first_write: int | None) -> list[tuple[int, int]]:
    """The body moves after the first write, as (step, dx)."""
    if first_write is None:
        return []
    return [(t, a["dx"]) for t, a in enumerate(found.actions, 1)
            if a["type"] == "move_body" and t > first_write]  # fmt: skip


def due_point(teacher: Trajectory, criteria: Sequence[Criterion]) -> dict[str, int] | None:
    """The teacher's due point: {step, dx, k}, or None when it makes no body move after its first
    write."""
    moves = _later(teacher, _first_write(teacher))
    if not moves:
        return None
    step, dx = moves[0]
    first = _matched(teacher, criteria)
    k = next(j for j in range(1, len(criteria) + 2) if first.get(j, step) >= step) - 1
    return {"step": step, "dx": dx, "k": k}


def _wrong(found: Trajectory, final: Mapping[tuple[int, int], Any]) -> list[int]:
    """The steps of `found`'s wrong writes: each `write` or `erase` that leaves a cell different
    from `final` (module docstring)."""
    wrong = []
    for t, action in enumerate(found.actions, 1):
        if action["type"] not in ("write", "erase"):
            continue
        before, after = found.worlds[t - 1], found.worlds[t]
        changed = {p for p in {*before, *after} if before.get(p, EMPTY) != after.get(p, EMPTY)}
        if any(after.get(p, EMPTY) != final.get(p, EMPTY) for p in changed):
            wrong.append(t)
    return wrong


def trace(
    agent: Trajectory, criteria: Sequence[Criterion], final: Mapping[tuple[int, int], Any]
) -> dict[str, Any]:
    """The agent's trace against `final`, the teacher's final workspace: {f, matched, t_star,
    later, first_write, walk, no_write, steps, submitted}: an episode ends only at a Submit or at
    the step limit, so `submitted` is whether its last action is a `submit`."""
    first = _matched(agent, criteria)
    f = next(j for j in range(1, len(criteria) + 2) if j not in first)
    steps = len(agent.actions)
    since = first[f - 1] if f > 1 else 0
    t_star = next((t for t in _wrong(agent, final) if t > since), steps + 1)
    first_write = _first_write(agent)
    before = agent.actions if first_write is None else agent.actions[: first_write - 1]
    return {
        "f": f,
        "matched": first,
        "t_star": t_star,
        "later": _later(agent, first_write),
        "first_write": first_write,
        "walk": sum(a["dx"] for a in before if a["type"] == "move_body"),
        "no_write": first_write is None,
        "steps": steps,
        "submitted": bool(agent.actions) and agent.actions[-1]["type"] == "submit",
    }


def _missed(found: Mapping[str, Any], named: Sequence[NamedCriterion]) -> dict[str, Any]:
    return {"number": found["f"], "name": named[found["f"] - 1].name}


def classify(
    due: Mapping[str, int] | None,
    found: Mapping[str, Any],
    *,
    solved: bool,
    named: Sequence[NamedCriterion],
) -> dict[str, Any]:
    """A 5x5 agent's problem: {class, before_k, missed, f_minus_k, all_reached}."""
    made: dict[str, Any] = {"class": None, "before_k": None, "missed": None, "f_minus_k": None,
                            "all_reached": None}  # fmt: skip
    if solved:
        return {**made, "class": "solved"}
    if due is None:
        return {**made, "class": "no move due"}
    if found["f"] <= due["k"]:
        return {**made, "class": "c"}
    if found["f"] > len(named):
        return {**made, "class": "all reached", "all_reached": _end(due, found, len(named))}
    move = next((t for t, dx in found["later"] if dx == due["dx"] and t < found["t_star"]), None)
    if move is None:
        return {**made, "class": "a"}
    reached = found["matched"].get(due["k"], 0)
    return {**made, "class": "b", "before_k": move < reached, "missed": _missed(found, named),
            "f_minus_k": found["f"] - due["k"]}  # fmt: skip


def _end(due: Mapping[str, int] | None, found: Mapping[str, Any], n: int) -> str:
    """Where a problem that matched all `n` milestones failed: at the move, when the teacher's
    move is due after its last milestone (k = n) and the agent made no matching move after it
    first matched milestone n; otherwise at the submission."""
    last = found["matched"][n]
    moved = any(dx == due["dx"] and t > last for t, dx in found["later"]) if due else False
    return "move" if due is not None and due["k"] == n and not moved else "submission"


def reading(
    due: Mapping[str, int] | None,
    teacher_walk: int,
    found: Mapping[str, Any],
    *,
    solved: bool,
    named: Sequence[NamedCriterion],
    ones: int,
) -> dict[str, Any]:
    """A main agent's problem: {solved, walk, missed, all_reached, after_last}."""
    if solved:
        return {"solved": True, "walk": None, "missed": None, "all_reached": None,
                "after_last": None}  # fmt: skip
    walk = found["walk"]
    against = "shorter" if walk < teacher_walk else "longer" if walk > teacher_walk else "equal"
    made: dict[str, Any] = {
        "solved": False,
        "walk": {"cells": walk, "against_teacher": against, "no_write": found["no_write"]},
        "missed": None,
        "all_reached": None,
        "after_last": None,
    }
    n = len(named)
    if found["f"] <= n:
        x = named[found["f"] - 1].cells[0][0]  # the first cell the step writes
        made["missed"] = {**_missed(found, named), "column": ones - x + 1}
        return made
    made["all_reached"] = _end(due, found, n)
    # t* is read from milestone n (f = n + 1): a wrong write after it lies within the steps
    made["after_last"] = {"wrong_write": found["t_star"] <= found["steps"],
                          "submitted": found["submitted"]}  # fmt: skip
    return made


def control(teacher: Trajectory, criteria: Sequence[Criterion]) -> str | None:
    """Why the teacher's own demonstration fails the classification, or None: it must have a due
    point, make no wrong write, and make its first matching move, before t*, at the due point's
    step."""
    due = due_point(teacher, criteria)
    if due is None:
        return "no later move: no move is due"
    final = teacher.worlds[-1]
    wrong = _wrong(teacher, final)
    if wrong:
        return f"wrong write at step {wrong[0]}: a cell left different from its final workspace"
    found = trace(teacher, criteria, final)
    move = next((t for t, dx in found["later"] if dx == due["dx"] and t < found["t_star"]), None)
    if move != due["step"]:
        return f"its first matching move before t* is at {move}, not at step {due['step']}"
    return None


# The report (module docstring)

OPERATIONS = ("addition", "subtraction")
GROUPS = {"main": "main", FIVE: "5x5"}  # the rules' name, the report's


def gather(
    launch_files: Sequence[str | Path], specification: str | Path
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Each agent of the launch files' rounds read from its trajectories, and the teacher
    control's failures (module docstring): (agents, failed)."""
    plan = expand(load_specification(Path(specification)))
    rules = load_rules(RULES)
    agents: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    teachers: dict[tuple[str, str, str], Any] = {}
    for launch_file in launch_files:
        launch = load_launch_file(launch_file)
        given = launch.settings
        settings = validate_settings(
            RunSettings, load_config(Path(given)) if isinstance(given, str) else given
        )
        name, _ = ROUNDS[settings.part]
        wanted = rules.levels(name)
        for entry in entries(Path(launch.ledger)):
            levels = entry["configuration"]
            if (entry["status"] not in _DONE or entry["invalidation"] is not None
                    or levels["operation"] not in OPERATIONS
                    or any(levels.get(f) != v for f, v in wanted.items())):  # fmt: skip
                continue
            folder = Path(launch.outputs) / entry["id"] / RECORDS
            agent = {"group": GROUPS[name], "operation": levels["operation"],
                     "run": entry["run"], "id": entry["id"], "device": None,
                     "assessed_on": None, "missing": not folder.is_dir(), "problems": 0,
                     "left_out": 0, "readings": []}  # fmt: skip
            if not agent["missing"]:
                condition = f"{levels['view']} {levels['utterances']}"
                _read(agent, RecordStore(folder), plan, condition, teachers, failed)
            agents.append(agent)
    return agents, failed


def _read(
    agent: dict[str, Any],
    store: RecordStore,
    plan: Any,
    condition: str,
    teachers: dict[tuple[str, str, str], Any],
    failed: list[dict[str, str]],
) -> None:
    """Read one agent's problems into `agent` (`gather`)."""
    made = store.load_document(f"results/{RESULT}")
    task = load_task(plan.tasks[agent["operation"]])
    environment = {**plan.conditions[condition], "step_limit": dict(plan.pass_budget)}
    agent.update({"device": made["device"], "assessed_on": made["assessed_on"],
                  "problems": len(made["problems"]), "left_out": len(made["differs"])})  # fmt: skip
    with asyncio.Runner() as runner:  # one loop for the batch
        for record_id in sorted(store.record_ids()):
            problem = record_id.split(":", 1)[1]
            if problem in made["differs"]:
                continue
            record = store.read(record_id)
            assert record.header.reset is not None  # a full record, as the rerun's store keeps
            inputs = record.header.reset.info["inputs"]
            named = task.named_criteria(inputs)
            criteria = [c.cells for c in named]
            key = (agent["operation"], condition, json.dumps(inputs, sort_keys=True))
            if key not in teachers:
                shown = trajectory(demonstrate(task, environment, plan.teacher, inputs,
                                               record_id="trace-l8", runner=runner))  # fmt: skip
                why = control(shown, criteria)
                if why is not None:
                    failed.append({"problem": problem, "view": condition, "why": why})
                final = shown.worlds[-1]
                teachers[key] = (due_point(shown, criteria), trace(shown, criteria, final)["walk"],
                                 final)  # fmt: skip
            due, teacher_walk, final = teachers[key]
            agent_trajectory = trajectory(record)
            found = trace(agent_trajectory, criteria, final)
            solved = made["values"][problem]["exact"] == 1
            agent["readings"].append(
                classify(due, found, solved=solved, named=named) if agent["group"] == "5x5"
                else reading(due, teacher_walk, found, solved=solved, named=named,
                             ones=agent_trajectory.ones)
            )  # fmt: skip


def _five(agents: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """One table row of 5x5 agents: counts, shares of the classified, (b)'s timing, missed
    milestones (by number) and f - k, and the all-reached problems by their end, apart."""
    counts = dict.fromkeys(("solved", "no move due", "a", "b", "c"), 0)
    timing = {"before k": 0, "after k": 0}
    missed: collections.Counter[tuple[int, str]] = collections.Counter()
    past: collections.Counter[int] = collections.Counter()
    ends = {"move": 0, "submission": 0}
    for read in (r for a in agents for r in a["readings"]):
        if read["class"] == "all reached":
            ends[read["all_reached"]] += 1
            continue
        counts[read["class"]] += 1
        if read["class"] == "b":
            timing["before k" if read["before_k"] else "after k"] += 1
            missed[read["missed"]["number"], read["missed"]["name"]] += 1
            past[read["f_minus_k"]] += 1
    classified = counts["a"] + counts["b"] + counts["c"]
    shares = {c: counts[c] / classified for c in "abc"} if classified else None
    return {
        "counts": {**counts, "left out": sum(a["left_out"] for a in agents)},
        "shares": shares,
        "b timing": timing,
        "b missed": {name: count for (_, name), count in sorted(missed.items())},
        "b f-k": dict(sorted(past.items())),
        "all reached": ends,
    }


def _main(agents: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """One table row of main agents: counts, walks, first missed milestones (by number, then
    column), ends, and what the problems that failed at the move did after their last
    milestone."""
    readings = [r for a in agents for r in a["readings"]]
    unsolved = [r for r in readings if not r["solved"]]
    walk = dict.fromkeys(("shorter", "equal", "longer", "no write"), 0)
    missed: collections.Counter[tuple[int, int, str]] = collections.Counter()
    ends = {"move": 0, "submission": 0}
    at_move = dict.fromkeys(("problems", "wrong write", "submitted", "reached the step limit"), 0)
    for read in unsolved:
        walk[read["walk"]["against_teacher"]] += 1
        walk["no write"] += read["walk"]["no_write"]
        if read["missed"] is not None:
            m = read["missed"]
            missed[m["number"], m["column"], f"{m['name']} (column {m['column']})"] += 1
        if read["all_reached"] is not None:
            ends[read["all_reached"]] += 1
        if read["all_reached"] == "move":
            after = read["after_last"]
            at_move["problems"] += 1
            at_move["wrong write"] += after["wrong_write"]
            at_move["submitted" if after["submitted"] else "reached the step limit"] += 1
    counts = {"solved": len(readings) - len(unsolved), "unsolved": len(unsolved),
              "left out": sum(a["left_out"] for a in agents)}  # fmt: skip
    return {"counts": counts, "walk": walk,
            "missed": {label: count for (_, _, label), count in sorted(missed.items())},
            "all reached": ends, "at the move": at_move}  # fmt: skip


def tabulate(agents: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The report's tables: by group and operation, each run's row and the pooled row; the
    agents with problems left out by the rerun check; the agents missing."""
    present_ = [a for a in agents if not a["missing"]]
    made: dict[str, Any] = {}
    for group, row in (("5x5", _five), ("main", _main)):
        made[group] = {}
        for operation in OPERATIONS:
            held = sorted((a for a in present_ if (a["group"], a["operation"]) == (group,
                           operation)), key=lambda a: a["run"])  # fmt: skip
            if held:
                made[group][operation] = {"runs": {a["run"]: row([a]) for a in held},
                                          "pooled": row(held)}  # fmt: skip
    made["left out"] = [
        {"id": a["id"], "group": a["group"], "operation": a["operation"], "run": a["run"],
         "left out": a["left_out"], "problems": a["problems"], "device": a["device"],
         "assessed_on": a["assessed_on"]}
        for a in present_ if a["left_out"]
    ]  # fmt: skip
    made["missing"] = [a["id"] for a in agents if a["missing"]]
    return made


def finish(
    agents: Sequence[Mapping[str, Any]],
    failed: Sequence[Mapping[str, str]],
    folder: str | Path,
) -> dict[str, Any]:
    """Stop, writing nothing, on a failed teacher control or an agent differing on more than
    `LIMIT` of its problems; otherwise tabulate and write `traces-l8.json` and `traces-l8.md` in
    `folder`. The tables.

    Raises:
        ValueError: Either stop, naming what stopped it.
    """
    if failed:
        named = "; ".join(f"{f['problem']} under {f['view']}: {f['why']}" for f in failed)
        raise ValueError(f"the teacher control failed, so nothing is written: {named}")
    over = [a for a in agents if a["problems"] and a["left_out"] / a["problems"] > LIMIT]
    if over:
        named = "; ".join(
            f"{a['id']}: {a['left_out']} of {a['problems']} "
            f"({100 * a['left_out'] / a['problems']:.1f} %), rerun on {a['device']}, tested "
            f"on {a['assessed_on']}" for a in over
        )  # fmt: skip
        raise ValueError(f"more than {LIMIT:.0%} of an agent's problems differ: {named}")
    made = tabulate(agents)
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    document = {"tables": made, "agents": list(agents)}
    (out / "traces-l8.json").write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    (out / "traces-l8.md").write_text(_markdown(made), encoding="utf-8")
    return made


def _percent(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f} %"


def _markdown(made: Mapping[str, Any]) -> str:
    """The tables as Markdown (`finish`)."""
    lines = ["# The trace check at L = 8\n"]
    for operation, held in made["5x5"].items():
        lines += [f"## The 5x5 agents, {operation}\n",
                  "| Run | Solved | No move due | (a) | (b) | (c) | (a) % | (b) % | (c) % | (b) "
                  "before k | (b) after k | Left out |",
                  "|" + " --- |" * 12]  # fmt: skip
        for run, row in [*held["runs"].items(), ("pooled", held["pooled"])]:
            c, sh, t = row["counts"], row["shares"] or {}, row["b timing"]
            lines.append(f"| {run} | {c['solved']} | {c['no move due']} | {c['a']} | {c['b']} | "
                         f"{c['c']} | {_percent(sh.get('a'))} | {_percent(sh.get('b'))} | "
                         f"{_percent(sh.get('c'))} | {t['before k']} | {t['after k']} | "
                         f"{c['left out']} |")  # fmt: skip
        pooled = held["pooled"]
        missed = ", ".join(f"{k}: {v}" for k, v in pooled["b missed"].items()) or "none"
        past = ", ".join(f"{k}: {v}" for k, v in pooled["b f-k"].items()) or "none"
        ends = pooled["all reached"]
        lines += ["", f"(b)'s first missed milestones, pooled: {missed}.", "",
                  f"(b) by f - k, pooled: {past}.", "",
                  f"All reached and unsolved, pooled: at the move {ends['move']}, at the "
                  f"submission {ends['submission']}.\n"]  # fmt: skip
    for operation, held in made["main"].items():
        lines += [f"## The main agents, {operation}\n",
                  "| Run | Solved | Unsolved | Walk shorter | Walk equal | Walk longer | No "
                  "write | All reached, failed at the move | All reached, failed at submission | "
                  "Left out |",
                  "|" + " --- |" * 10]  # fmt: skip
        for run, row in [*held["runs"].items(), ("pooled", held["pooled"])]:
            c, w, e = row["counts"], row["walk"], row["all reached"]
            lines.append(f"| {run} | {c['solved']} | {c['unsolved']} | {w['shorter']} | "
                         f"{w['equal']} | {w['longer']} | {w['no write']} | {e['move']} | "
                         f"{e['submission']} | {c['left out']} |")  # fmt: skip
        lines += ["", "First missed milestones, pooled:", ""]
        lines += [f"- {k}: {v}" for k, v in held["pooled"]["missed"].items()] or ["- none"]
        at = held["pooled"]["at the move"]
        if at["problems"]:
            lines += ["", f"The {at['problems']} problems that failed at the move: "
                      f"{at['wrong write']} made a wrong write after their last milestone; "
                      f"{at['submitted']} submitted, {at['reached the step limit']} reached the "
                      "step limit."]  # fmt: skip
        lines.append("")
    lines.append("## Left out by the rerun check\n")
    lines += [f"- {a['id']} ({a['group']}, {a['operation']}, run {a['run']}): {a['left out']} of "
              f"{a['problems']}, rerun on {a['device']}, tested on {a['assessed_on']}"
              for a in made["left out"]] or ["None."]  # fmt: skip
    lines += ["", "## Missing\n", *([f"- {i}" for i in made["missing"]] or ["None."]), ""]
    return "\n".join(lines)
