"""Verification and the teacher pass.

`verify` works from the stored files and the plan alone, never from the builder's state:
1. **checksums**: every file against the manifest; a stale store is reported and nothing else
   is checked;
2. **inputs**: each item made again from its inputs, through the task, is the item;
3. **counts**: each cell holds its planned count;
4. **disjointness**: no source key in two collections (unreserved ones, and for a holdout the
   baseline's stores, included), or in two groups of one collection; for a round's part whose
   plan names `against`, none in those collections of those parts, the earlier draws;
5. **uniqueness**: no source key twice in a group, except in an unreserved collection, which may
   hold both operand orders;
6. **labels**: each item's `families` tag equals the task's own labels, and its target `family`,
   if it has one, is among them.

Items are read from the stored lines directly, with SSAPling's codec: SSAPling's own loading
refuses a repeated source key, which is what verification exists to find.

`teacher_pass` demonstrates every item (unreserved ones too, for every part but a holdout) under
every condition, in worker processes if asked, checking each demonstration's answer and semantic
writes, and runs each task's edge-case check settings: every teacher check but `context`
(teachers/checks.py). With `keep`, it stores the trajectories it makes (never for a holdout).
With no findings it writes `teacher-pass.json`: T_teach per item and condition, the longest
sentence and semantic step, and the checks' results.
"""

import asyncio
import functools
import json
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ssapling.core import load_config, validate_settings
from ssapling.data import Drawn, Provenance, RecordStore, batches, codecs
from ssapling.tasks import Instance

from ssap_arithmetic.tasks import load_task
from ssap_arithmetic.teachers import demonstrate
from ssap_arithmetic.teachers.checks import (
    CHECKS,
    Demonstration,
    TeacherCheckSettings,
    answers,
    longest_semantic_step,
    longest_sentence,
    semantic_writes,
    subject_from,
)

from .build import MANIFEST, checksums, loaded_tasks
from .demonstrations import FINGERPRINT, record_of
from .membership import is_holdout
from .plan import Plan, SamplingTask, cell_label, seed_label, unreserved_problems

__all__ = ["PASS", "Finding", "read_collection", "stale", "stored_items", "teacher_pass", "verify"]

PASS = "teacher-pass.json"
EDGE_CHECKS = tuple(name for name in CHECKS if name != "context")  # C_max: an experiment setting


@dataclass(frozen=True)
class Finding:
    """Something wrong: where, and what."""

    where: str
    problem: str

    def __str__(self) -> str:
        return f"{self.where}: {self.problem}"


def verify(
    plan: Plan, root: Path, *, part: str, tasks: Mapping[str, SamplingTask] | None = None
) -> list[Finding]:
    """Everything wrong with the stored `part` of `root` (a holdout, such as "holdout-1" or
    "holdout-2", or a round's part, such as "baseline" or "redesign"); [] if nothing."""
    target = Path(root) / part
    changed = stale(target)
    if changed:
        return changed
    tasks = tasks or loaded_tasks(plan)
    findings: list[Finding] = []
    for name in plan.tasks:
        task = tasks[name]
        items = stored_items(target / name)
        findings += _rebuilt(name, task, items)
        findings += _counts(plan, name, part, items)
        places: dict[Any, str] = {}
        for unreserved, cells in plan.unreserved[name].items():
            for instance in (i for params in cells for i in unreserved_problems(task, params)):
                places.setdefault(instance.equivalence_key, unreserved)  # both orders allowed
        if is_holdout(part):
            for collection, drawn in stored_items(Path(root) / "baseline" / name).items():
                for d in drawn:
                    places.setdefault(d.instance.equivalence_key, f"baseline {collection}")
        else:
            for other, names in plan.against.items():
                held = stored_items(Path(root) / other / name)
                for collection in names:
                    if collection not in held:
                        findings.append(
                            Finding(name, f"{other} holds no collection {collection!r} to check "
                                          "against")
                        )  # fmt: skip
                        continue
                    for d in held[collection]:
                        places.setdefault(d.instance.equivalence_key, f"{other} {collection}")
        findings += _separation(name, items, places)
        findings += _labels(name, task, items)
    return findings


def stored_items(store: Path) -> dict[str, list[Drawn]]:
    """Every collection in a task's store, by name, read line by line."""
    directory = Path(store) / "collections"
    found = {}
    for path in sorted(directory.glob("*.jsonl")):
        header, items = read_collection(path)
        found[header["name"]] = items
    return found


def read_collection(path: Path) -> tuple[dict[str, Any], list[Drawn]]:
    """A stored collection's header and items, decoded with the codec its header names."""
    raw = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    codec = codecs.create(raw[0]["codec"])
    header, *docs = (codec.decode(doc) for doc in raw)
    items = [Drawn(Instance(**doc["instance"]), Provenance(**doc["provenance"])) for doc in docs]
    return header, items


def stale(target: Path) -> list[Finding]:
    """Every file of a stored part whose checksum isn't the manifest's."""
    manifest = json.loads((target / MANIFEST).read_text(encoding="utf-8"))
    recorded: dict[str, str] = manifest["files"]
    actual = checksums(target, skip=(MANIFEST, PASS))
    return [
        Finding(f"{target.name}/{path}", "its checksum doesn't match the manifest's")
        for path in sorted(set(recorded) | set(actual))
        if recorded.get(path) != actual.get(path)
    ]


def _rebuilt(name: str, task: SamplingTask, items: Mapping[str, list[Drawn]]) -> list[Finding]:
    findings = []
    for collection, drawn in items.items():
        for d in drawn:
            item, again = d.instance, task.instance(d.instance.inputs)
            same = (again.id, again.inputs, again.reference, again.equivalence_key) == (
                item.id,
                item.inputs,
                item.reference,
                item.equivalence_key,
            ) and all(item.descriptors.get(k) == v for k, v in again.descriptors.items())
            if not same:
                findings.append(
                    Finding(
                        f"{name}/{collection}/{item.id}",
                        "made again from its inputs, it isn't the stored item",
                    )
                )
    return findings


def _counts(plan: Plan, name: str, part: str, items: Mapping[str, list[Drawn]]) -> list[Finding]:
    found: dict[str, int] = {}
    for drawn in items.values():
        for d in drawn:
            where = d.provenance.collection or ""
            found[where] = found.get(where, 0) + 1
    planned = {
        f"{seed_label(f'{c.name}/{g.name}')} at {cell_label(cell.params)}": cell.count
        for c in plan.collections[name]
        if c.holdout == is_holdout(part)
        for g in c.groups
        for cell in g.cells
    }
    return [
        Finding(f"{name}/{where}", f"{planned.get(where, 0)} planned, {found.get(where, 0)} found")
        for where in sorted(set(planned) | set(found))
        if planned.get(where, 0) != found.get(where, 0)
    ]


def _separation(
    name: str, items: Mapping[str, list[Drawn]], places: dict[Any, str]
) -> list[Finding]:
    """Disjointness between collections, then between groups; uniqueness within a group."""
    findings = []
    for collection, drawn in items.items():
        groups: dict[Any, str] = {}
        for d in drawn:
            key, group = (
                d.instance.equivalence_key,
                (d.provenance.collection or "").split(" at ")[0],
            )
            if key in places:
                findings.append(
                    Finding(
                        name,
                        f"source {key} is in both {places[key]} and {collection} ({d.instance.id})",
                    )
                )
            elif key in groups and groups[key] != group:
                findings.append(Finding(name, f"source {key} is in both {groups[key]} and {group}"))
            elif key in groups:
                findings.append(Finding(name, f"source {key} is twice in {collection} ({group})"))
            groups.setdefault(key, group)
        for key in groups:
            places.setdefault(key, collection)
    return findings


def _labels(name: str, task: SamplingTask, items: Mapping[str, list[Drawn]]) -> list[Finding]:
    findings = []
    for collection, drawn in items.items():
        for d in drawn:
            stored = tuple(d.instance.descriptors.get("families", ()))
            own = tuple(task.families(d.instance.inputs))
            target = d.instance.descriptors.get("family")
            if stored != own:
                findings.append(
                    Finding(
                        f"{name}/{collection}/{d.instance.id}",
                        f"tagged {stored}, but its procedure gives {own}",
                    )
                )
            elif target is not None and target not in own:
                findings.append(
                    Finding(
                        f"{name}/{collection}/{d.instance.id}",
                        f"drawn for {target}, which isn't among {own}",
                    )
                )
    return findings


# The teacher pass


def teacher_pass(
    plan: Plan,
    root: Path,
    *,
    part: str,
    tasks: Mapping[str, SamplingTask] | None = None,
    workers: int = 0,
    chunk: int = 8,
    keep: Path | None = None,
) -> list[Finding]:
    """Demonstrate every item of `part` under every condition, and run the edge-case checks.

    Args:
        keep: A new directory to store the trajectories in (data.demonstrations).

    Returns:
        The findings; with none, `teacher-pass.json` is written in `root / part`.

    Raises:
        ValueError: `keep` for a holdout, or a `keep` that already holds trajectories.
    """
    target = Path(root) / part
    tasks = tasks or loaded_tasks(plan)
    if keep is not None:
        if is_holdout(part):
            raise ValueError("a holdout's trajectories are never kept, only its T_teach")
        for name in plan.tasks:
            for condition, settings in plan.conditions.items():
                store = RecordStore(Path(keep) / part / name / condition)  # documents: never packed
                store.save_document(FINGERPRINT, record_of(tasks[name], settings, plan.teacher))
    jobs = list(_jobs(plan, target, tasks, unreserved=not is_holdout(part)))
    demonstrate_chunk = functools.partial(
        _demonstrate_chunk,
        tasks=dict(plan.tasks),
        conditions={name: dict(c) for name, c in plan.conditions.items()},
        teacher=dict(plan.teacher),
        step_limit=dict(plan.pass_budget),
        keep=None if keep is None else str(Path(keep) / part),
    )
    done = [
        result
        for batch in batches(jobs, demonstrate_chunk, batch_size=chunk, workers=workers)
        for result in batch
    ]
    findings: list[Finding] = []
    t_teach: dict[str, dict[str, dict[str, int]]] = {c: {} for c in plan.conditions}
    sentence: dict[str, dict[str, Any]] = {}
    step: dict[str, dict[str, Any]] = {}
    for task, item, condition, seen in done:
        where = f"{task}/{item} under {condition}"
        if not seen["answer"]:
            findings.append(Finding(where, "the teacher's answer isn't exact"))
        if not seen["replay"]:
            findings.append(Finding(where, "its semantic writes don't replay"))
        t_teach[condition].setdefault(task, {})[item] = seen["t_teach"]
        said = seen["sentence"]
        if said is not None and len(said) > sentence.get(condition, {}).get("length", 0):
            sentence[condition] = {
                "sentence": said,
                "length": len(said),
                "task": task,
                "item": item,
            }
        if seen["step"][0] > step.get(condition, {}).get("length", 0):
            step[condition] = {
                "length": seen["step"][0],
                "which": seen["step"][1],
                "task": task,
                "item": item,
            }
    checks = {name: _edge_checks(path) for name, path in plan.teacher_checks.items()}
    for name, results in checks.items():
        for check, result in results.items():
            if check != "settings" and not result["passed"]:
                findings.append(
                    Finding(
                        f"{name}: edge-case check {check} ({results['settings']})",
                        result["finding"],
                    )
                )
    if not findings:
        written = {
            "conditions": {name: dict(c) for name, c in plan.conditions.items()},
            "teacher": dict(plan.teacher),
            "budget": dict(plan.pass_budget),
            "t_teach": t_teach,
            "longest_sentence": sentence,
            "longest_semantic_step": step,
            "checks": checks,
        }
        text = json.dumps(written, indent=1, ensure_ascii=False) + "\n"
        (target / PASS).write_bytes(text.encode("utf-8"))
    return findings


def _jobs(
    plan: Plan, target: Path, tasks: Mapping[str, SamplingTask], *, unreserved: bool
) -> Iterator[tuple[str, str, dict[str, Any]]]:
    """(task, item id, inputs) for every item to demonstrate, in a fixed order."""
    for name in plan.tasks:
        for drawn in stored_items(target / name).values():
            for d in drawn:
                yield name, d.instance.id, dict(d.instance.inputs)
        if unreserved:
            for cells in plan.unreserved[name].values():
                for params in cells:
                    for instance in unreserved_problems(tasks[name], params):
                        yield name, instance.id, dict(instance.inputs)


@functools.cache
def _task(where: str) -> Any:
    return load_task(where)


def _demonstrate_chunk(
    jobs: Iterable[tuple[str, str, dict[str, Any]]],
    *,
    tasks: Mapping[str, str],
    conditions: Mapping[str, Mapping[str, Any]],
    teacher: Mapping[str, Any],
    step_limit: Mapping[str, Any],
    keep: str | None,
) -> list[tuple[str, str, str, dict[str, Any]]]:
    """Each job's demonstration under each condition, kept only as what the pass records (and,
    with `keep`, stored)."""
    done = []
    with asyncio.Runner() as runner:  # one event loop for the chunk (teachers.demonstrate)
        for name, item, inputs in jobs:
            task = _task(tasks[name])
            for condition, settings in conditions.items():
                environment = {**settings, "step_limit": dict(step_limit)}
                record = demonstrate(
                    task, environment, teacher, inputs, record_id=item, runner=runner
                )
                if keep is not None:
                    RecordStore(Path(keep) / name / condition, compress=True).write(record)
                shown = [Demonstration(item, condition, environment, record)]
                length, which, _, _ = longest_semantic_step(shown)
                done.append(
                    (
                        name,
                        item,
                        condition,
                        {
                            "answer": answers(shown, task).passed,
                            "replay": semantic_writes(shown, task).passed,
                            "t_teach": len(record.steps),
                            "sentence": longest_sentence(shown),
                            "step": (length, which),
                        },
                    )
                )
    return done


def _edge_checks(path: str) -> dict[str, Any]:
    """Every check but the context check, on the check settings at `path`."""
    subject = subject_from(validate_settings(TeacherCheckSettings, load_config(Path(path))))
    results: dict[str, Any] = {"settings": path}
    for name in EDGE_CHECKS:
        result = CHECKS[name](subject)
        results[name] = {"passed": result.passed, "finding": result.finding}
    return results
