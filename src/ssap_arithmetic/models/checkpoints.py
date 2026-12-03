"""A run's checkpoints, for restoring its model.

A run is a store SSAPling's runner wrote: it holds the `run` document, and the
`checkpoints/<stages>` documents its `checkpoint` stage writes, each with every component's
exported state under `components`, the model's under `model`. A run made by teach_and_save also
holds a `model` document naming the model and its settings, so the viewer can build it again:

    checkpoints(run)                    # ("checkpoints/3", "checkpoints/1"): latest first
    snapshots(run)                      # ("best/best-all/2",): best snapshots, latest first
    run_model(run)                      # {"model": "MODULE:NAME", "settings": {...}}, or None
    model_state(run, "checkpoints/3")   # the model's exported state, for restore_state

A best snapshot (train/best.py's `best/<name>/<stage>`) holds the model's state under `model`,
not under `components`; `model_state` reads either. `checkpoints` lists only the checkpoints, as
the holdout tests and the redesign's analyses expect.

A run's store writes every document with one codec. A store with the `torch` codec
(models/torch/codec.py), as a PyTorch model's run has, needs PyTorch to read any of them: the codec
is registered whenever a run is opened, where PyTorch is installed, and without it a read is
refused, saying which extra installs it. Nothing here imports PyTorch otherwise.
"""

import re
from pathlib import Path
from typing import Any

from ssapling.core import UnknownComponentError
from ssapling.data import RecordStore

__all__ = ["MODEL", "checkpoints", "is_run", "model_state", "opened", "run_model", "snapshots"]

MODEL = "model"
"""The model's role in a checkpoint's components, and the name of the run's model document."""

_CHECKPOINT = re.compile(r"(?:^|/)checkpoints/(\d+)$")
_SNAPSHOT = re.compile(r"^(?:resume-\d+/)?best/[^/]+/(\d+)$")


def is_run(path: Path) -> bool:
    """Whether `path` holds a run: a store with a `run` document. Nothing is written to it."""
    path = Path(path)
    return (path / "manifest.json").is_file() and "run" in RecordStore(path).document_names()


def opened(run: Path) -> RecordStore:
    """The run's store, opened without writing to it.

    Raises:
        ValueError: `run` is not a run: no store's manifest, or no `run` document.
    """
    run = Path(run)
    if not (run / "manifest.json").is_file():
        raise ValueError(f"{run} is not a run: it has no SSAPling store manifest")
    store = RecordStore(run)
    if "run" not in store.document_names():
        raise ValueError(f"{run} is not a run: its store has no `run` document")
    _register_torch()
    return store


def checkpoints(run: Path) -> tuple[str, ...]:
    """The run's checkpoints, latest first: by the number of stages they were taken after.

    Raises:
        ValueError: `run` is not a run.
    """
    return _latest_first(run, _CHECKPOINT)


def snapshots(run: Path) -> tuple[str, ...]:
    """The run's best snapshots, `best/<name>/<stage>` in any session, latest first by stage.

    Raises:
        ValueError: `run` is not a run.
    """
    return _latest_first(run, _SNAPSHOT)


def _latest_first(run: Path, pattern: re.Pattern[str]) -> tuple[str, ...]:
    """The run's documents `pattern` matches, by the stage it captures, latest first; ties by
    name, reversed."""
    found = [
        (int(match.group(1)), name)
        for name in opened(run).document_names()
        if (match := pattern.search(name))
    ]
    return tuple(name for _, name in sorted(found, reverse=True))


def run_model(run: Path) -> dict[str, Any] | None:
    """The run's model document: the model as MODULE:NAME and its settings; None if it has none.

    Raises:
        ValueError: `run` is not a run.
    """
    store = opened(run)
    if MODEL not in store.document_names():
        return None
    document = _load(store, MODEL)
    return {"model": document["model"], "settings": document["settings"]}


def model_state(run: Path, checkpoint: str) -> Any:
    """The model's exported state in the run's checkpoint `checkpoint`, or in its best snapshot of
    that name (the snapshot's `model`).

    Raises:
        ValueError: `run` is not a run; it has no such checkpoint or snapshot; the checkpoint or
            snapshot has no `model` state; or it was written with the `torch` codec and PyTorch
            isn't installed.
    """
    store = opened(run)
    if checkpoint not in checkpoints(run):
        if checkpoint not in snapshots(run):
            raise ValueError(f"{run} has no checkpoint {checkpoint!r}")
        snapshot = _load(store, checkpoint)
        if MODEL not in snapshot:
            raise ValueError(
                f"{run}'s {checkpoint} holds no `model` state; it holds {sorted(snapshot)}"
            )
        return snapshot[MODEL]
    components = _load(store, checkpoint).get("components", {})
    if MODEL not in components:
        raise ValueError(
            f"{run}'s {checkpoint} holds no `model` state; it holds {sorted(components) or 'none'}"
        )
    return components[MODEL]


def _load(store: RecordStore, name: str) -> dict[str, Any]:
    """The store's document `name`, refused clearly when its codec needs PyTorch.

    Raises:
        ValueError: It was written with the `torch` codec, and PyTorch isn't installed.
    """
    try:
        return store.load_document(name)
    except UnknownComponentError as error:
        raise ValueError(
            f"{store.root}'s {name} was written with the `torch` codec, which needs PyTorch: "
            "install it with `uv sync --extra torch-cpu` (or your GPU's extra, --extra torch-cuXXX)"
        ) from error


def _register_torch() -> None:
    """Register the `torch` codec, where PyTorch is installed."""
    try:
        from ssap_arithmetic.models.torch import register_components

        register_components()
    except ImportError:  # no PyTorch: a torch checkpoint is refused when it is read
        pass
