"""Main trained longer: the continuation.

Each of the main configuration's baseline runs is resumed from its selected checkpoint at 3e-4,
with that checkpoint's optimiser state, and continued until its processed steps up to its
selected checkpoint plus the continuation's equal those of the redesign's 5x5 view run (at 1e-4)
with the same seed; its final state is the agent. The steps are the cost ledger's
`trained_steps` (processed steps) on the selected path; it stops at the end of the first block
that reaches the target, the overshoot recorded; its stream continues where training ended; its
problems and updates are reported beside its steps.

    settings = load_config("configs/baseline/run.yaml")  # the baseline's
    continue_run(entry, source, output, target=..., settings=settings, learning_rate=3e-4)

`source` is the baseline run's output (training ends by restoring the selected checkpoint and
then checkpointing, so its last checkpoint holds the selected agent, with the model's optimiser
and schedule, the cost ledger, the window carry and the run's counters as training left them).
`entry` is its ledger entry (configuration, run, seed, sub-seeds), from which the run function
builds the same components the run was built from, on the baseline's settings with the main
configuration's rate (configs/main-trained-longer.yaml's, `learning_rate`): the same model
settings and rate, and the same stream (part baseline, the training_stream sub-seed, the
baseline's and the first holdout's rejected sources); on `device` with `workers`, as `train`.

The source's `model` document, its `resumes/<k>`, its last checkpoint and then its `run`
document are copied into `output` (`run` last, so a copy cut short isn't taken for a run and
is finished when started again), so the source is never written to, and SSAPling's
`Runner.resume` restores that checkpoint there: the draw count goes on from training's end, so
the first problem drawn is one the run never drew. Then the controller below decides one block
of D0's training (the main curriculum's one stage over every eligible length pair, the
configuration's windows) and a checkpoint, again and again, until the ledger's selected-path
`trained_steps` reach the target; nothing is validated, selected or restored. Started again on
the same output, it resumes from its latest checkpoint, so no block is trained twice; started on
an output that has ended, it returns its document.

The rate: the agent's schedule is min(1, (u + 1) / (warm-up + 1)) of the base rate after u
updates, restored with the optimiser, so past the warm-up (50 updates; the sources are past
1,000) every step is at 3e-4, whatever the problems drawn or the protocol's cap.
"""

import asyncio
import hashlib
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ssapling.data import RecordStore
from ssapling.train import RunContext, Runner

from ssap_arithmetic.evidence.design import Run
from ssap_arithmetic.models.checkpoints import MODEL, checkpoints, is_run, opened
from ssap_arithmetic.study.run import _gpu, _resources, _save_session, _sessions, paper_run
from ssap_arithmetic.train.ledgers import CostLedger

__all__ = ["CONTINUATION", "Continuation", "Skipped", "continue_run", "selected_steps"]

CONTINUATION = "continuation"  # the document the continuation ends with
_CHECKPOINT = {"stage": "checkpoint", "settings": {}}


class Skipped(Exception):  # noqa: N818 (the printed line says the seed is skipped)
    """The source's processed steps up to its selected checkpoint already reach the target."""


class Continuation:
    """Decides a continuation: a block of training, then a checkpoint, until the cost ledger's
    selected-path `trained_steps` reach `target`; then it stops.

    It keeps no state of its own: at every checkpoint the next decision is a block of training
    or the end, which the ledger says. So the state it is given back on a resume (the source's
    run controller's, or its own) is set aside.

    Args:
        training: The training decision: D0's one training entry, as its curriculum decides it.
        target: The selected-path processed steps to reach.
    """

    def __init__(self, training: dict[str, Any], target: int) -> None:
        self.training = training
        self.target = target
        self.saving = False  # a block was just trained: its checkpoint is next

    def decide(self, context: RunContext, last_error: Exception | None) -> dict[str, Any] | None:
        """The next entry: the checkpoint after a block, a block while the target isn't reached,
        else None.

        Raises:
            Exception: `last_error`.
        """
        if last_error is not None:
            raise last_error
        if self.saving:
            self.saving = False
            return _CHECKPOINT
        if _trained(context.components["ledger"]) >= self.target:
            return None
        self.saving = True
        return self.training

    def export_state(self) -> dict[str, Any]:
        """Nothing: see the class docstring."""
        return {}

    def restore_state(self, state: Mapping[str, Any]) -> None:
        """Set `state` aside: see the class docstring."""


def continue_run(
    entry: Mapping[str, Any],
    source: str | Path,
    output: str | Path,
    *,
    target: int,
    settings: Mapping[str, Any],
    learning_rate: float,
    device: str | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    """Continue the source's trained agent to `target` processed steps in `output` (module
    docstring); the `continuation` document.

    Raises:
        Skipped: `target` is no more than the source's processed steps up to its selected
            checkpoint; nothing is written.
    """
    source, output = Path(source), Path(output)
    original = opened(source)
    last = checkpoints(source)[0]
    saved = original.load_document(last)
    start = selected_steps(source)
    if target <= start:
        raise Skipped(
            f"{entry['id']}: its processed steps up to its selected checkpoint ({start:,}) reach "
            f"the target ({target:,}), so the seed is skipped"
        )
    resuming = is_run(output)
    if resuming and CONTINUATION in RecordStore(output).document_names():
        document: dict[str, Any] = opened(output).load_document(CONTINUATION)
        return document
    planned = Run(
        configuration=dict(entry["configuration"]),
        run=entry["run"],
        wave=1,
        seed=entry["seed"],
        learning_rate=learning_rate,
    )
    run = paper_run(settings, device=device, workers=workers)
    parts = run.parts(planned, entry["sub_seeds"], output)
    store = RecordStore(output, codec=parts.codec)
    if not resuming:  # `run` last: a copy cut short isn't a run, and is finished next time
        names = original.document_names()
        held = set(store.document_names())
        for name in [MODEL, *(n for n in names if n.startswith("resumes/")), last, "run"]:
            if name not in held:
                store.save_document(name, original.load_document(name))
    curriculum = parts.controller.curriculum
    stages = {training.stage for training in curriculum.settings.training.values()}
    (training,) = [e for e in curriculum.procedure() if e["stage"] in stages]  # D0's one
    controller = Continuation(training, target)
    runner = Runner.resume(store, components=parts.components, controller=controller)
    gpu = _gpu(parts.components[MODEL])
    began = time.monotonic()
    try:
        asyncio.run(runner.run())
    finally:  # each session's resources, an interrupted one's too
        _save_session(store, _resources(gpu, time.monotonic() - began))
    now = _ledger(store.load_document(checkpoints(output)[0])).costs()
    was = _ledger(saved).costs()
    final = int(now["selected_path"]["trained_steps"])
    stream = parts.components["stream"]
    digests = "\n".join(sorted(stream.reserved._digests)).encode("utf-8")
    sessions = _sessions(store)
    document = {
        "source": entry["id"],
        "part": run.settings.part,
        "start": int(start),
        "target": int(target),
        "final": final,
        "steps_added": final - int(start),
        "overshoot": final - int(target),
        "problems_added": int(now["total"]["problems"] - was["total"]["problems"]),
        "updates_added": int(now["total"]["updates"] - was["total"]["updates"]),
        "stream": {
            "part": run.settings.part,
            "seed": stream.seed,
            "reserved": hashlib.sha256(digests).hexdigest(),
        },
        "device": sessions["device"],
        "wall_clock_seconds": sessions["wall_clock_seconds"],
        "peak_memory_bytes": sessions["peak_memory_bytes"],
    }
    store.save_document(CONTINUATION, document)
    return document


def selected_steps(source: str | Path) -> int:
    """The processed steps on the selected path at a run's last checkpoint: for a trained run,
    its processed steps up to its selected checkpoint."""
    return _trained(_ledger(opened(Path(source)).load_document(checkpoints(Path(source))[0])))


def _ledger(checkpoint: Mapping[str, Any]) -> CostLedger:
    """The cost ledger a checkpoint document holds."""
    ledger = CostLedger()
    ledger.restore_state(checkpoint["components"]["ledger"])
    return ledger


def _trained(ledger: CostLedger) -> int:
    """The ledger's processed steps on the selected path: `trained_steps`."""
    return int(ledger.costs()["selected_path"].get("trained_steps", 0))
