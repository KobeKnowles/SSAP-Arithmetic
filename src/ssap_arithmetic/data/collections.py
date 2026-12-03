"""Loading collections for one condition, with unreserved collections served alongside.

    collections = load(root, "baseline", "addition", task, "5x5 U1", purpose="evaluation",
                       log=AccessLog(path), label="block-1")
    collections.get("in-range", purpose="evaluation")   # held out: SSAPling's gate
    collections.get("shortest")                         # unreserved: served to anyone

Every item carries the condition's T_teach in its inputs, as `t_teach`, where the workspace's
step limit reads it. An unreserved collection (the shortest problems) is enumerated from the
task, never stored, so every load gives the same items in the same order; only its T_teach is
stored. A holdout's store opens only for the holdout's purpose, refused before any of its files
is read. Every load and every `get` is written to the access log. A holdout collection's `get` is
logged for the purpose its store was opened for: SSAPling's assessment asks for every held-out
collection with its own token, `purpose="evaluation"`, which isn't what testing on the holdout
opened it for.

`only(keep)` gives the same collections holding only the items a rule keeps: what the longer
step limit runs again, and the uniform sample's problems a stored parameter set is tested on.
They are served, gated and logged as the whole ones are.

For testing, `load` also records on the `Loaded` it returns the condition's workspace settings,
as the part's teacher pass recorded them, so the agent is tested in the workspace its T_teach
came from; and each stored collection's declared groupings (the part's manifest's `report`),
which a test must report. An unreserved collection declares none. For provenance, it records the
condition's name and the sha256 of the part's manifest, so a result names the exact collections
it came from. For retention, given `presented` (the exposure record's presentations at the
selected checkpoint), it marks each unreserved item (the shortest problems) with the descriptor
`presentations`, its count there, 0 if absent.
"""

import dataclasses
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ssapling.data import Collections, Drawn, Provenance, Record, RecordStore

from .access import AccessLog
from .build import MANIFEST
from .membership import is_holdout
from .plan import SamplingTask, unreserved_problems
from .verify import PASS

__all__ = ["Loaded", "load", "unreserved_items"]


class Loaded(Collections):
    """A task's collections for one condition: the stored ones, held out as SSAPling holds them
    out, and the unreserved ones, served to anyone and reserving nothing (SSAPling's extending
    guide, "Change what collections serve and reserve"). Every `get` is logged: for the purpose
    given to `get`, or, when the store was opened for one (`opened_for`, a holdout's store's),
    for that purpose.

    That no stored collection holds an unreserved problem is verification's check.

    Attributes:
        store: The store the collections came from, as `<part>/<task>`.
        condition: The condition they were loaded for, such as "5x5 U1".
        manifest: The sha256 of the part's manifest, in hex.
        workspace: The condition's workspace settings (view, utterances, NoOp, L_u), without a
            step limit, which is the test's.
        groupings: Each stored collection's declared groupings, by collection name.
    """

    def __init__(
        self,
        source: object,
        *,
        source_name: str,
        unreserved: Mapping[str, tuple[Drawn, ...]],
        log: AccessLog,
        store: str,
        label: str,
        condition: str,
        manifest: str,
        workspace: Mapping[str, Any],
        groupings: Mapping[str, tuple[str, ...]],
        opened_for: str | None = None,
    ) -> None:
        super().__init__(source, source_name=source_name)
        self._unreserved = dict(unreserved)
        self._name = source_name
        self._log, self._label, self._opened_for = log, label, opened_for
        self.store, self.condition, self.manifest = store, condition, manifest
        self.workspace, self.groupings = dict(workspace), dict(groupings)

    def get(self, name: str, *, purpose: str | None = None) -> tuple[Drawn, ...]:
        """The collection `name`, logged first, whether or not it is then refused."""
        logged = purpose if self._opened_for is None else self._opened_for
        self._log.opened(name, store=self.store, purpose=logged, label=self._label)
        if name in self._unreserved:
            return self._unreserved[name]
        return super().get(name, purpose=purpose)

    def trajectories(
        self, name: str, *, purpose: str | None = None, read: Callable[[str], Record]
    ) -> dict[str, Record]:
        """The stored trajectories of the collection's items, by id, through `read` (from
        `data.demonstrations.stored`). The items come through `get`, so a held-out collection's
        trajectories are behind the same gate, and the opening is logged."""
        return {d.instance.id: read(d.instance.id) for d in self.get(name, purpose=purpose)}

    def only(self, keep: Callable[[Drawn], bool]) -> "Loaded":
        """These collections, each holding the items `keep` takes, in its order:
        the same store, condition, manifest, workspace and groupings, and every `get` gated and
        logged as these are. Nothing is logged by choosing."""
        chosen = Loaded(
            self.source,
            source_name=self._name,
            unreserved={
                name: tuple(drawn for drawn in items if keep(drawn))
                for name, items in self._unreserved.items()
            },
            log=self._log,
            store=self.store,
            label=self._label,
            condition=self.condition,
            manifest=self.manifest,
            workspace=self.workspace,
            groupings=self.groupings,
            opened_for=self._opened_for,
        )
        for name in super().names():
            items = super().get(name, purpose="evaluation")  # the gate's own token: no log
            chosen.add(name, [d for d in items if keep(d)], held_out=super().held_out(name))
        return chosen

    def names(self) -> tuple[str, ...]:
        return (*super().names(), *self._unreserved)

    def held_out(self, name: str) -> bool:
        return False if name in self._unreserved else super().held_out(name)

    def __contains__(self, name: object) -> bool:
        return name in self._unreserved or super().__contains__(name)


def load(
    root: Path,
    part: str,
    task_name: str,
    task: SamplingTask,
    condition: str,
    *,
    purpose: str | None,
    log: AccessLog,
    label: str,
    collections: Sequence[str] | None = None,
    presented: Mapping[str, int] | None = None,
) -> Loaded:
    """One task's collections from `root / part`, for `condition`: all of them, or those named.

    With `presented` (`Exposure.presented()` at the selected checkpoint), every unreserved item
    (the shortest problems) carries the descriptor `presentations`, its count there, 0 if absent;
    stored collections are unchanged.

    Raises:
        PermissionError: `part` is a holdout and `purpose` isn't the holdout's purpose; raised
            before any of its files is opened.
        LookupError: No teacher results for the condition, or for an item.
    """
    baseline = json.loads((Path(root) / "baseline" / MANIFEST).read_text(encoding="utf-8"))
    if is_holdout(part) and purpose != baseline["holdout_purpose"]:
        raise PermissionError(
            f"a holdout opens only for {baseline['holdout_purpose']!r}, not for {purpose!r}"
        )
    target = Path(root) / part
    store = f"{part}/{task_name}"
    stored = RecordStore(target / task_name).load_collections(task, source_name=task_name)
    unreserved = {} if is_holdout(part) else baseline["tasks"][task_name]["unreserved"]
    wanted = list(collections) if collections is not None else [*stored.names(), *unreserved]
    t_teach, workspace = _from_teacher_pass(target / PASS, condition, task_name, wanted)
    manifest = (target / MANIFEST).read_bytes()
    declared = json.loads(manifest)["tasks"][task_name]
    groupings = {
        name: tuple(declared["collections"][name]["report"]) for name in wanted if name in stored
    }  # an unknown name is refused below, by SSAPling
    served = {
        name: _with_t_teach(
            unreserved_items(task, task_name, name, [_params(p) for p in unreserved[name]]),
            t_teach, name, condition,
        )
        for name in wanted
        if name in unreserved
    }  # fmt: skip
    if presented is not None:
        served = {name: _with_presentations(items, presented) for name, items in served.items()}
    loaded = Loaded(
        task,
        source_name=task_name,
        unreserved=served,
        log=log,
        store=store,
        label=label,
        condition=condition,
        manifest=hashlib.sha256(manifest).hexdigest(),
        workspace=workspace,
        groupings=groupings,
        opened_for=purpose if is_holdout(part) else None,  # the holdout's purpose, checked
    )
    for name in wanted:
        log.opened(name, store=store, purpose=purpose, label=label)
        if name not in unreserved:
            items = _with_t_teach(stored.get(name, purpose="evaluation"), t_teach, name, condition)
            loaded.add(name, items, held_out=stored.held_out(name))
    return loaded


def unreserved_items(
    task: SamplingTask, task_name: str, name: str, cells: Sequence[Mapping[str, Any]]
) -> tuple[Drawn, ...]:
    """An unreserved collection: every problem at its cells (only those a cell's `ids` name, when
    it names some), in the task's order."""
    items: list[Drawn] = []
    for params in cells:
        for instance in unreserved_problems(task, params):
            provenance = Provenance(
                source=task_name, collection=name, sampler="every_problem", params=dict(params),
                seed=0, position=len(items),
            )  # fmt: skip
            items.append(Drawn(instance, provenance))
    return tuple(items)


def _params(params: Mapping[str, Any]) -> dict[str, Any]:
    """A cell's params from the manifest, lists back to tuples."""
    return {k: tuple(v) if isinstance(v, list) else v for k, v in params.items()}


def _from_teacher_pass(
    path: Path, condition: str, task_name: str, wanted: Sequence[str]
) -> tuple[dict[str, int], dict[str, Any]]:
    """The task's T_teach by item under `condition`, and the condition's workspace settings, as
    the teacher pass recorded them."""
    recorded = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    under = recorded.get("t_teach", {}).get(condition)
    if under is None:
        raise LookupError(
            f"no teacher results under {condition!r} for {', '.join(wanted)} in {path.parent}; "
            "run the teacher pass under it first"
        )
    found: dict[str, int] = under.get(task_name, {})
    return found, dict(recorded["conditions"][condition])


def _with_t_teach(
    items: Sequence[Drawn], t_teach: Mapping[str, int], name: str, condition: str
) -> tuple[Drawn, ...]:
    with_t_teach = []
    for d in items:
        if d.instance.id not in t_teach:
            raise LookupError(f"{name}: no T_teach for {d.instance.id} under {condition!r}")
        inputs = {**d.instance.inputs, "t_teach": t_teach[d.instance.id]}
        with_t_teach.append(Drawn(dataclasses.replace(d.instance, inputs=inputs), d.provenance))
    return tuple(with_t_teach)


def _with_presentations(items: Sequence[Drawn], presented: Mapping[str, int]) -> tuple[Drawn, ...]:
    """Each item with the descriptor `presentations`: its count in `presented`, 0 if absent."""
    marked = []
    for d in items:
        descriptors = {**d.instance.descriptors, "presentations": presented.get(d.instance.id, 0)}
        marked.append(Drawn(dataclasses.replace(d.instance, descriptors=descriptors), d.provenance))
    return tuple(marked)
