"""The agent as a model, registered with SSAPling as `agent`.

It meets SSAPling's model contract (`act`, `reset_episode`, `learning_operations`, `learn`,
`set_evaluating`, `export_state`, `restore_state`), with `reset_memory`, `evaluate_loss` and the
model interface's declarations, so the paper's run and the launcher take it unchanged.

**Learning** (`learn("learn_from_batch", batch=Steps)`): one update per batch of B episodes, each
run in order from Z0. The objective is L = L_BC + λ L_TC (`losses`), weighted per step, against
the batch's targets. Gradient through the state (Z and STM's cards) is cut in overlapping chunks:
every W steps, the last W steps' losses are backpropagated through the last 2W, so every step
reaches back at least W steps and at most 2W - 1; the state's values are carried through the
whole episode either way.

**Acting**, one step for the lanes asking together (`lanes.LaneBatcher`), each with its own Z,
cards and last view: perceive and remember; under U1 the utterance, generated character by
character by the decoder until EOS, or L_u characters, after which EOS fills the slot's last
position; then the action, its type chosen, then that type's argument. Each lane has its own
generator, seeded `seed` plus the lane's number in the order lanes began, for decoders that
sample. `teacher_forced_step` runs the same path fed the teacher's said slot instead, and returns
every score: training's outputs must equal it at every step.

**Strict fp32**: learning, the teacher-forced outputs and every step run inside
`computing("fp32", device)`, so on a GPU neither matrix products nor cuDNN's convolutions use
TF32 (PyTorch allows it for convolutions by default), and each GPU computes alike.

**The masks** are the same in training and acting: the types the settings rule out (NoOp with
`noop` off, Submit under `end: correct`) are at -inf, and nothing else. The action module's type
scores come unmasked, and `_masked` masks them, in training and acting alike; training also gives
them unmasked, from which the loss scores each step's target type, so no mask masks a step's own
target.
"""

import contextlib
import copy
import dataclasses
import gc
import time
from collections.abc import Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import torch
from ssapling.core import validate_settings
from ssapling.models import Refusal
from torch.nn.utils.stateless import _reparametrize_module

from ssap_arithmetic.environments import PAD

from ...interface import Decision, Limits, Memory, missing_channels, write_report
from ...vocabulary import BOS, EOS, ActionTarget, utterance_text, workspace_action
from ..collation import Steps
from ..decoders import Greedy, make_decoder
from ..device import computing, cpu_state, resolve_device
from ..lanes import LaneBatcher
from ..layout import Layout, lay_out_observation
from ..losses import ARGUMENT_HEADS, EOS_CLASS, Losses, Outputs, counts, losses
from .memory import window
from .network import STEPWISE, AgentNetwork, Prepared, Read, State, spoken
from .optimiser import Optimiser
from .settings import AgentSettings

__all__ = ["AgentModel", "Lane", "StepRecord", "StepScores"]


@dataclass
class StepScores:
    """One lane's scores at one step: the type [6], each argument head's, and under U1 the
    characters [n, 129] (row j predicts said-slot position j; all L_u + 1 when teacher-forced)."""

    action_type: torch.Tensor
    arguments: dict[str, torch.Tensor]
    characters: torch.Tensor | None


@dataclass
class StepRecord:
    """What one lane did at its last step: the workspace action (None when teacher-forced), the
    said slot, its scores, how many lanes the step's pass served, and its step report."""

    action: dict[str, Any] | None
    said: list[int]
    scores: StepScores
    lanes: int
    report: dict[str, Any]


@dataclass
class Lane:
    """One lane's memory between steps: whether its episode has begun; Z [L, d] (None: Z0); its
    visible cards [n, T, d], oldest first; its last view's cells and arm [H, W]; its generator;
    and the cards it has written this problem."""

    begun: bool
    z: torch.Tensor | None
    cards: torch.Tensor
    cells: torch.Tensor
    arm: torch.Tensor
    generator: torch.Generator
    written: int = 0


@contextlib.contextmanager
def _uncollected() -> Iterator[None]:
    """For a CUDA graph capture: dead cycles collected first, then the cyclic garbage collector
    off until the capture ends, and restored after. A graph freed by the collector inside
    another's capture invalidates it, and PyTorch (2.14) doesn't collect before one."""
    was = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        if was:
            gc.enable()


@dataclass
class _Graph:
    """A captured run of acting's decoder: the graph, the inputs it reads and the scores it
    writes."""

    graph: Any
    z: torch.Tensor
    inputs: torch.Tensor
    scores: torch.Tensor


GRAPHED = ("new", "cards", "visible", "age", "keys", "values", "mask")
"""The prepared fields training's step loop reads, the inputs of its CUDA graphs with Z."""

DIFFERENTIABLE = frozenset({"z", "cards", "keys", "values"})
"""The graphs' inputs that take a gradient."""


@dataclass
class _Loop:
    """A captured chunk of training's step loop: the forward and backward graphs; the inputs
    the forward reads and the Z [B, W, L, d] it writes; the gradient of that Z the backward
    reads, and the gradients it writes, one per input (None for those without) and per
    parameter."""

    forward: Any
    backward: Any
    inputs: list[torch.Tensor]
    latest: torch.Tensor
    gradient: torch.Tensor
    grads: list[torch.Tensor | None]


class _Replay(torch.autograd.Function):
    """A captured step loop as one autograd step: forward, its inputs copied in and the graph
    replayed; backward (once per chunk, then again when the chunk after carries its gradient),
    the gradient copied in and the backward graph replayed. What a graph writes is copied out, so
    the next replay can't change a value autograd still holds (a parameter's .grad among them)."""

    @staticmethod
    def forward(ctx: Any, loop: _Loop, *tensors: torch.Tensor) -> torch.Tensor:
        ctx.loop = loop
        _load(loop.inputs, tensors[: len(loop.inputs)])
        loop.forward.replay()
        return loop.latest.clone()

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        loop: _Loop = ctx.loop
        loop.gradient.copy_(gradient)
        loop.backward.replay()
        return (None, *(None if g is None else g.clone() for g in loop.grads))


def _load(inputs: list[torch.Tensor], given: Sequence[torch.Tensor]) -> None:
    """Copy `given` into a graph's `inputs`."""
    with torch.no_grad():
        for into, x in zip(inputs, given, strict=True):
            into.copy_(x)


class AgentModel:
    """The agent (module docstring)."""

    Settings: ClassVar[type[AgentSettings]] = AgentSettings
    learning_operations = frozenset({"learn_from_batch"})
    signals: frozenset[str] = frozenset()
    labels: tuple[str, ...] = ()
    limits: Limits | None = None
    memory: Memory = "problem"

    def __init__(self, config: AgentSettings | Mapping[str, Any]) -> None:
        self.settings = validate_settings(AgentSettings, config)
        chosen = self.settings
        length = chosen.max_utterance_length if chosen.utterances == "U1" else None
        self.layout = Layout((chosen.fov[0], chosen.fov[1]), length)
        self.device = resolve_device(chosen.device)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(chosen.seed)
            self.network = AgentNetwork(chosen)
        self.network.to(self.device)
        self.optimiser = Optimiser(
            self.network,
            learning_rate=chosen.learning_rate,
            warmup=chosen.warmup,
            weight_decay=chosen.weight_decay,
            clip=chosen.clip,
        )
        self.decoder = make_decoder(chosen.decoding)
        self.weights = {"bc": 1.0, "tc": chosen.utterance_weight}
        self._lanes: dict[Hashable, Lane] = {}
        self._begun = 0  # lanes begun so far, which seeds each one's generator
        self._last: dict[Hashable, StepRecord] = {}
        self._evaluating = False
        self._batcher: LaneBatcher[Mapping[str, Any], Any] = LaneBatcher(self._serve)
        self.passes: list[int] = []
        """The lanes each acting pass served, in order."""
        self.model_seconds = 0.0
        """The time spent in acting passes."""
        self._graphs: dict[tuple[int, int], _Graph] = {}  # acting's decoder, by (M, n)
        self._pool: Any = None  # the memory the graphs share, on a GPU
        self._loops: dict[tuple[Any, ...], _Loop] = {}  # training's step loop, by its shapes

    # Declarations

    @property
    def channels(self) -> tuple[str, ...]:
        """The observation fields it reads: the view's, and the utterance under U1."""
        view = ("cells", "arm", "x", "y")
        return (*view, "utterance") if self.layout.utterance_length is not None else view

    def accepts_description(self, kind: str, description: Any) -> bool | Refusal:
        """Whether it handles an environment's observations: only if they give every channel;
        the refusal names the channels missing."""
        missing = missing_channels(self.channels, description) if kind == "observation" else ()
        if missing:
            return Refusal(f"it reads channels the environment doesn't give: {', '.join(missing)}")
        return True

    # Learning

    def outputs(self, batch: Steps) -> Outputs:
        """The scores of every step of `batch`, teacher-forced, each episode from Z0; run in
        chunks of the window, as learning runs, the state carried from each to the next."""
        batch = batch.to(self.device)
        rows, steps = batch.action_type.shape
        size = self.settings.window or steps
        state = self.network.start(rows)
        parts = []
        with computing("fp32", self.device):
            for begin in range(0, steps, size):
                outputs, state = self._run(batch, begin, min(steps, begin + size), state)
                parts.append(outputs)
        return _joined(parts)

    def gradients(self, batch: Steps) -> Losses:
        """The losses of `batch`, with gradients through the state cut in overlapping chunks of
        the window, accumulated on the parameters; the losses are those of the whole batch. Each
        chunk's losses are over the whole batch's counts, so the chunks' gradients add up to the
        batch's (truncated) gradient.

        Each step runs forward once: a chunk starts from the state the chunk before it ended
        with, detached; its losses' gradient reaches that state, and is carried on into the
        chunk before (and no further), whose graph is kept until then. So every step's gradient
        reaches back W to 2W - 1 steps, as if each chunk re-ran the W steps before it.

        With `rows`, a batch of more rows is taken in parts of at most that many, in order, so
        the gradient is accumulated over smaller parts of the batch where memory requires it:
        each part is run as the batch is, its losses over the whole batch's counts too, so the
        parts' gradients add up to the batch's, and only one part's graph is held at a time."""
        batch = batch.to(self.device)
        rows = batch.action_type.shape[0]
        size = self.settings.rows or rows
        totals = counts(batch)
        if rows <= size:
            return losses(self._accumulate(batch, totals), batch, self.weights)
        parts = [
            self._accumulate(_rows(batch, first, min(rows, first + size)), totals)
            for first in range(0, rows, size)
        ]
        return losses(_stacked(parts), batch, self.weights)

    def _accumulate(self, batch: Steps, totals: Mapping[str, torch.Tensor]) -> Outputs:
        """The gradient of `batch`'s losses, over `totals`, added on the parameters, chunk by
        chunk (`gradients`); its outputs, detached."""
        rows, steps = batch.action_type.shape
        size = self.settings.window or steps
        state = self.network.start(rows)
        parts: list[Outputs] = []
        for chunk in range(-(-steps // size)):
            begin, end = chunk * size, min(steps, (chunk + 1) * size)
            start = state if chunk == 0 else _cut(state)
            with computing("fp32", self.device):
                outputs, after = self._chunk(batch, begin, end, start, totals)
                if chunk > 0:  # on into the chunk before, whose graph then goes
                    _carry(state, start)
            state = after
            parts.append(outputs)
        return _joined(parts)

    def _chunk(
        self,
        batch: Steps,
        begin: int,
        end: int,
        start: State,
        totals: Mapping[str, torch.Tensor],
    ) -> tuple[Outputs, State]:
        """Steps `begin` to `end` - 1 from `start`, their losses (over the batch's `totals`)
        backpropagated, the graph kept for the chunk after: their outputs, detached, and the
        state after them."""
        outputs, after = self._run(batch, begin, end, start)
        share = losses(outputs, _slice(batch, begin, end), self.weights, denominators=totals)
        torch.autograd.backward(share.total, retain_graph=True)
        return _detached(outputs), after

    def learn(self, operation: str, *, batch: Steps) -> dict[str, float]:
        """One update on `batch` (`learn_from_batch`); the losses before it, by name.

        Raises:
            ValueError: Another operation.
            RuntimeError: The model is evaluating.
            FloatingPointError: The batch's loss isn't finite; no update is taken.
        """
        if operation not in self.learning_operations:
            raise ValueError(f"the agent learns only by learn_from_batch, not {operation!r}")
        if self._evaluating:
            raise RuntimeError(
                "the model is evaluating, so it doesn't learn: set_evaluating(False)"
            )
        self.network.train()
        self.optimiser.zero()
        found = self.gradients(batch)
        if not torch.isfinite(found.total):
            raise FloatingPointError(
                f"the losses {_floats(found)} of the batch of {', '.join(batch.record_ids)} "
                "aren't finite: no update taken"
            )
        self.optimiser.step()
        return _floats(found)

    def evaluate_loss(self, batch: Steps) -> dict[str, float]:
        """The teacher-forced losses of `batch`, changing nothing."""
        with torch.no_grad():
            return _floats(losses(self.outputs(batch), batch.to(self.device), self.weights))

    def set_evaluating(self, evaluating: bool) -> None:
        self._evaluating = evaluating
        self.network.train(not evaluating)

    def _run(self, batch: Steps, begin: int, end: int, state: State) -> tuple[Outputs, State]:
        """The outputs of steps `begin` to `end` - 1 of `batch`, teacher-forced, from `state`;
        and the state after them. Perceiving, saying and acting depend on their step alone, so
        they run over every step at once, and so does the part of remembering that doesn't
        depend on Z (`prepare`); the rest goes step by step."""
        network = self.network
        rows, count = batch.action_type.shape[0], end - begin
        heard = None if batch.heard is None else batch.heard[:, begin:end].flatten(0, 1)
        percept = network.perceive(
            batch.cells[:, begin:end].flatten(0, 1),  # (B * n, H, W)
            batch.arm[:, begin:end].flatten(0, 1),  # (B * n, H, W)
            batch.x,
            batch.y,
            heard,  # (B * n, L_u), or None
        )
        prepared = network.prepare(state, percept, rows, count, begin == 0)
        parity = begin // (self.settings.window or batch.action_type.shape[1]) % 2
        latest, state = self._recur(state, prepared, parity)  # (B, n, L, d)
        z = latest.flatten(0, 1)  # (B * n, L, d)
        said = None if batch.said is None else batch.said[:, begin:end].flatten(0, 1)
        kinds, arguments = network.action(z, percept.view, None if said is None else spoken(said))
        unmasked = kinds.reshape(rows, count, -1)  # (B, n, 6)
        kinds = _masked(network, kinds)
        characters = None
        if said is not None:
            scores = network.utterance(z, said)  # (B * n, L_u + 1, 129)
            characters = scores.reshape(rows, count, *scores.shape[1:])  # (B, n, L_u + 1, 129)
        outputs = Outputs(
            kinds.reshape(rows, count, -1),  # (B, n, 6)
            {name: s.reshape(rows, count, -1) for name, s in arguments.items()},  # (B, n, k)
            characters,
            unmasked,
        )
        return outputs, state

    def _recur(self, state: State, prepared: Prepared, parity: int) -> tuple[torch.Tensor, State]:
        """Each prepared step's Z [B, n, L, d] from `state`, step by step, and the state after
        them. On a GPU, replayed from CUDA graphs: the chunk's steps forward as one graph and
        their backward as another, captured the first time the chunk's shapes come, two of each
        shape, used by alternate chunks (`parity`), so a chunk's graph is still whole when the
        chunk after carries its gradient into it."""
        if self.device.type != "cuda":
            return _steps(self.network, state, prepared)
        count = prepared.new.shape[1]
        size = self.settings.window or count
        full = _padded(prepared, size)  # a short last chunk padded to W steps
        given = [state.z, *(getattr(full, name) for name in GRAPHED)]
        key = (parity, *(tuple(x.shape) for x in given))
        if key not in self._loops:
            self._loops[key] = self._capture_loop(given, full)
        parameters = list(self.network.parameters())
        latest = _Replay.apply(self._loops[key], *given, *parameters)[:, :count]  # (B, n, L, d)
        after = State(
            latest[:, -1],
            prepared.kept[:, -1],
            prepared.held[:, -1],
            prepared.cells[:, -1],
            prepared.arm[:, -1],
        )
        return latest, after

    def _capture_loop(self, given: list[torch.Tensor], prepared: Prepared) -> "_Loop":
        """Training's step loop for inputs of the shapes of `given` (Z, then `prepared`'s GRAPHED
        fields) as two CUDA graphs: the steps forward, reading copies of the inputs; the backward
        from Z's gradient to the inputs' and every parameter's. Run twice first, on the stream
        capture uses, as torch.cuda.make_graphed_callables does. The network runs on aliases of
        its parameters (the same memory, so every update shows), whose gradient nodes are the
        graphs' own: eager training's stay on its stream. The backward is captured keeping the
        graph, so its memory is never reused while the backward runs, and a second replay (the
        carry) reads the forward's saved values intact. Its gradients are copied out at each
        replay (`_Replay`)."""
        network = self.network
        inputs = [x.detach().clone() for x in given]
        for name, x in zip(("z", *GRAPHED), inputs, strict=True):
            x.requires_grad_(name in DIFFERENTIABLE)
        aliases = {name: p.detach().requires_grad_() for name, p in network.named_parameters()}
        wanted = [x for x in inputs if x.requires_grad] + list(aliases.values())

        def run() -> torch.Tensor:
            fields: dict[str, Any] = dict(zip(GRAPHED, inputs[1:], strict=True))
            step = dataclasses.replace(prepared, **fields)
            # A prepared step reads only Z of the state before it.
            start = State(
                inputs[0], step.kept[:, 0], step.held[:, 0], step.cells[:, 0], step.arm[:, 0]
            )
            with _reparametrize_module(network, aliases):
                return _steps(network, start, step)[0]

        with torch.cuda.device(self.device), torch.enable_grad():
            pool = torch.cuda.graph_pool_handle()
            side = torch.cuda.Stream()  # type: ignore[no-untyped-call]
            torch.cuda.synchronize()
            with torch.cuda.stream(side):
                for _ in range(2):
                    found = run()
                    torch.autograd.grad(found, wanted, torch.ones_like(found), allow_unused=True)
                del found
            torch.cuda.synchronize()
            forward = torch.cuda.CUDAGraph()
            with _uncollected(), torch.cuda.graph(forward, pool=pool, stream=side):
                latest = run()  # (B, W, L, d)
            gradient = torch.zeros_like(latest)
            backward = torch.cuda.CUDAGraph()
            with _uncollected(), torch.cuda.graph(backward, pool=pool, stream=side):
                grads = torch.autograd.grad(
                    latest, wanted, gradient, allow_unused=True, retain_graph=True
                )
        found_grads = iter(grads)
        written = [next(found_grads) if x.requires_grad else None for x in inputs]
        written += list(found_grads)
        return _Loop(forward, backward, inputs, latest, gradient, written)

    # State

    def export_state(self) -> dict[str, Any]:
        """Parameters and the optimiser with its warm-up, all on the CPU, copied."""
        return {
            "parameters": cpu_state(self.network.state_dict()),
            "optimiser": cpu_state(self.optimiser.state_dict()),
        }

    def restore_state(self, state: Mapping[str, Any]) -> None:
        """Return to `state`, which is copied, so learning after it never changes it."""
        state = copy.deepcopy(dict(state))
        self.network.load_state_dict(state["parameters"])
        self.optimiser.load_state_dict(state["optimiser"])

    def export_parameters(self) -> dict[str, Any]:
        """The network's parameters alone, on the CPU, copied: what a stored set holds, without
        the optimiser's state."""
        parameters: dict[str, Any] = cpu_state(self.network.state_dict())
        return parameters

    def restore_parameters(self, parameters: Mapping[str, Any]) -> None:
        """Set the network's parameters to `parameters`, which are copied; the optimiser's
        state is left as it is."""
        self.network.load_state_dict(copy.deepcopy(dict(parameters)))

    # Episodes

    def reset_episode(self, *, key: Hashable | None = None) -> None:
        """Begin a new episode in lane `key`: from Z0, with no cards."""
        self.reset_memory(key=key)

    def reset_memory(self, *, key: Hashable | None = None) -> None:
        """Set lane `key`'s memory, Z and STM, back to its start."""
        self._lanes.pop(key, None)
        self._last.pop(key, None)

    async def act(self, observations: Mapping[str, Any], *, key: Hashable | None = None) -> Any:
        """The workspace action for `observations`, with its utterance under U1. Lanes asking
        together are served by one pass."""
        return await self._batcher.submit(key, observations)

    def diagnostics(self, *, key: Hashable | None = None) -> dict[str, Any]:
        """Lane `key`'s last step: its report (one act, with the read's gates and STM reads) and,
        acting, what it cost: how many lanes its pass served and how many characters it said."""
        record = self._last.get(key)
        if record is None:
            return {}
        if record.action is None:
            report: dict[str, Any] = _copied(record.report)
            return report
        spoken = len(record.action.get("utterance", ""))
        return {**_copied(record.report), "lanes": record.lanes, "characters": spoken}

    def last_step(self, key: Hashable | None = None) -> StepRecord | None:
        """What lane `key` did at its last step."""
        return self._last.get(key)

    def teacher_forced_step(
        self,
        observations: Sequence[Mapping[str, Any]],
        said: Sequence[Sequence[int]] | None,
        *,
        keys: Sequence[Hashable],
    ) -> list[StepScores]:
        """Each lane's scores for one step, fed the teacher's said slot (L_u + 1 tokens) instead
        of the decoder's characters; the lane's memory moves on as when acting."""
        records = self._advance(list(keys), observations, said)
        return [record.scores for record in records]

    def _serve(self, requests: Sequence[tuple[Hashable, Mapping[str, Any]]]) -> list[Any]:
        started = time.perf_counter()
        keys, seen = [key for key, _ in requests], [obs for _, obs in requests]
        records = self._advance(keys, seen, None)
        self.model_seconds += time.perf_counter() - started
        self.passes.append(len(requests))
        return [record.action for record in records]

    def _advance(
        self,
        keys: list[Hashable],
        observations: Sequence[Mapping[str, Any]],
        forced: Sequence[Sequence[int]] | None,
    ) -> list[StepRecord]:
        lanes = [self._lane(key) for key in keys]
        with torch.no_grad(), computing("fp32", self.device):
            records = self._step(lanes, observations, forced)
        for key, record in zip(keys, records, strict=True):
            self._last[key] = record
        return records

    def _lane(self, key: Hashable) -> Lane:
        if key not in self._lanes:
            chosen, network = self.settings, self.network
            seed = chosen.seed + self._begun
            self._begun += 1
            start = network.start(1)
            self._lanes[key] = Lane(
                begun=False,
                z=None,
                cards=start.cards[0],  # (0, T, d)
                cells=start.cells[0],  # (H, W)
                arm=start.arm[0],  # (H, W)
                generator=torch.Generator(device=self.device).manual_seed(seed),
            )
        return self._lanes[key]

    def _step(
        self,
        lanes: list[Lane],
        observations: Sequence[Mapping[str, Any]],
        forced: Sequence[Sequence[int]] | None,
    ) -> list[StepRecord]:
        network, device = self.network, self.device
        laid = [lay_out_observation(self.layout, observation) for observation in observations]
        heard = None
        if self.layout.utterance_length is not None:
            heard = torch.stack([one["heard"] for one in laid]).to(device)  # (N, L_u)
        percept = network.perceive(
            torch.stack([one["cells"] for one in laid]).to(device),  # (N, H, W)
            torch.stack([one["arm"] for one in laid]).to(device),  # (N, H, W)
            laid[0]["x"].to(device),
            laid[0]["y"].to(device),
            heard,
        )
        new = torch.tensor([not lane.begun for lane in lanes], device=device)  # (N,)
        state, read = network.remember(self._gather(lanes), percept, new)
        reports = self._reports(lanes, state, read)
        self._keep(lanes, state)
        said, characters = None, None
        if heard is not None:
            said, characters = self._say(lanes, read.z, forced)
        kinds, arguments = network.action(
            read.z, percept.view, None if said is None else spoken(said)
        )
        kinds = _masked(network, kinds)
        actions: list[dict[str, Any] | None] = [None] * len(lanes)
        if forced is None:
            actions = self._choose(lanes, kinds, arguments, said)
        # Each tensor to the host once, then each lane's row of it.
        kinds, arguments = kinds.cpu(), {name: s.cpu() for name, s in arguments.items()}
        characters = None if characters is None else characters.cpu()
        slots = [[] for _ in lanes] if said is None else said.tolist()
        records = []
        for i, action in enumerate(actions):
            scores = StepScores(
                kinds[i],
                {name: s[i] for name, s in arguments.items()},
                None if characters is None else characters[i],
            )
            records.append(StepRecord(action, slots[i], scores, len(lanes), reports[i]))
        return records

    def _reports(self, lanes: list[Lane], state: State, read: Read) -> list[dict[str, Any]]:
        """Each lane's step report: one act, its gates (each buffer's share of the read) and its
        STM reads (each card in its window, numbered since the problem began, and its weight,
        averaged over queries)."""
        visible, _ = window(state.present, self.settings.stm_context)  # (N, n)
        weights = read.stm.double().mean(1)  # (N, n + 1)
        rank = state.present.long().cumsum(1) - 1  # (N, n): each present card's place
        shares = read.shares.double()  # (N, buffers)
        names = list(self.network.registry.buffers)
        # Computed for every lane at once, then to the host once each.
        entered, held = read.entered.tolist(), state.present.sum(1).tolist()
        seen, places = visible.tolist(), rank.tolist()
        weights_, gates_ = weights.tolist(), (shares / shares.sum(1, keepdim=True)).tolist()
        reports = []
        for i, lane in enumerate(lanes):
            written = (lane.written if lane.begun else 0) + entered[i]
            reads = tuple(
                (written - held[i] + places[i][j], weights_[i][j])
                for j, sees in enumerate(seen[i])
                if sees
            )
            gates = dict(zip(names, gates_[i], strict=True))
            reports.append(write_report([Decision("act", gates=gates, stm_reads=reads)]))
            lane.written = written
        return reports

    def _gather(self, lanes: list[Lane]) -> State:
        """The lanes' memories as one state, their cards left-aligned, absent after."""
        network, chosen = self.network, self.settings
        z0 = network.memory.z0
        most = max(len(lane.cards) for lane in lanes)
        rows = len(lanes)
        cards = torch.zeros(rows, most, chosen.card_tokens, chosen.d, device=self.device)
        present = torch.zeros(rows, most, dtype=torch.bool, device=self.device)  # (N, n)
        for i, lane in enumerate(lanes):
            cards[i, : len(lane.cards)] = lane.cards  # (n_i, T, d)
            present[i, : len(lane.cards)] = True
        return State(
            z=torch.stack([z0 if lane.z is None else lane.z for lane in lanes]),  # (N, L, d)
            cards=cards,  # (N, n, T, d)
            present=present,
            cells=torch.stack([lane.cells for lane in lanes]),  # (N, H, W)
            arm=torch.stack([lane.arm for lane in lanes]),  # (N, H, W)
        )

    def _keep(self, lanes: list[Lane], state: State) -> None:
        """Each lane's memory after the step: its Z, the cards its window sees, its view."""
        kept = state.kept(self.settings.stm_context)  # each lane's visible cards first
        held = kept.present.sum(1).tolist()  # (N,): one wait for the host, for every lane
        for i, lane in enumerate(lanes):
            lane.begun = True
            lane.z = state.z[i]  # (L, d)
            lane.cards = kept.cards[i, : held[i]]  # (n_i, T, d)
            lane.cells, lane.arm = state.cells[i], state.arm[i]  # (H, W) each

    def _say(
        self, lanes: list[Lane], z: torch.Tensor, forced: Sequence[Sequence[int]] | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Each lane's said slot [N, L_u + 1] and its character scores: teacher-forced, all
        L_u + 1 positions; generated, those up to the last lane's EOS. A greedy decoder runs
        every position and is cut there after, with one wait for the host rather than one per
        character (a position after every lane's EOS changes nothing before it); a sampling
        decoder stops as soon as every lane has ended, so no generator is drawn after that."""
        network = self.network
        rows, length = z.shape[0], self.settings.max_utterance_length
        assert length is not None  # under U1
        if forced is not None:
            said = torch.tensor(forced, device=self.device)  # (N, L_u + 1)
            return said, network.utterance(z, said)  # (N, L_u + 1, 129)
        start = network.table.weight[BOS].expand(rows, 1, -1)  # (N, 1, d)
        inputs = start
        tokens: list[torch.Tensor] = []
        scores: list[torch.Tensor] = []
        done = torch.zeros(rows, dtype=torch.bool, device=self.device)  # (N,)
        greedy = isinstance(self.decoder, Greedy)
        ended: list[torch.Tensor] = []  # after each position, whether every lane has ended
        for j in range(length + 1):
            if not greedy and bool(done.all()):
                break
            last = self._decode(z, inputs)  # (N, 129)
            scores.append(last)
            if j == length:
                token = torch.full((rows,), EOS, device=self.device)  # (N,): L_u said
            else:
                choice = self._decide(lanes, last, "character")  # (N,)
                token = torch.where(choice == EOS_CLASS, EOS, choice)  # (N,)
            token = torch.where(done, PAD, token)  # (N,)
            done = done | (token == EOS)
            tokens.append(token)
            inputs = torch.cat([inputs, network.table(token)[:, None]], dim=1)  # (N, j + 2, d)
            ended.append(done.all())
        if greedy:  # up to the first position after which every lane has ended
            count = int(torch.stack(ended).long().argmax()) + 1
            tokens, scores = tokens[:count], scores[:count]
        said = torch.full((rows, length + 1), PAD, device=self.device)  # (N, L_u + 1)
        said[:, : len(tokens)] = torch.stack(tokens, dim=1)  # (N, j)
        return said, torch.stack(scores, dim=1)  # (N, j, 129)

    def _decode(self, z: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
        """The decoder's scores [N, 129] at the last of `inputs` [N, n, d], reading `z`
        [N, L, d]. On a GPU, replayed from a CUDA graph captured the first time the shape
        (M, n) comes, M the lanes rounded up to a power of two: the lanes are its first N rows,
        the rest spare, their scores discarded, so the graphs stay few however often the number
        of lanes changes (each row is decoded on its own, so a spare row never reaches a lane's).
        The same kernels on the same shapes, so bit-identical scores, without a launch for each of
        its kernels. The graphs share their memory, so each replay's scores are copied out at
        once."""
        if self.device.type != "cuda":
            return self.network.decode(z, inputs)[:, -1]
        rows = z.shape[0]
        shape = (1 << (rows - 1).bit_length(), inputs.shape[1])  # (M, n): 1, 2, 4, 8, ... rows
        if shape not in self._graphs:
            self._graphs[shape] = self._capture(shape[0], z, inputs)
        graph = self._graphs[shape]
        graph.z[:rows].copy_(z)
        graph.inputs[:rows].copy_(inputs)
        graph.graph.replay()
        return graph.scores[:rows].clone()

    def _capture(self, rows: int, z: torch.Tensor, inputs: torch.Tensor) -> "_Graph":
        """The decoder's last scores for `rows` rows of the shapes of `z` and `inputs`, theirs
        first and zeros after, as a CUDA graph reading copies of them (after one run on a side
        stream, which capture needs)."""
        with torch.cuda.device(self.device):
            if self._pool is None:
                self._pool = torch.cuda.graph_pool_handle()
            spare = rows - z.shape[0]  # the graph's inputs, outside its pool:
            z = torch.cat([z, z.new_zeros(spare, *z.shape[1:])])  # (M, L, d)
            inputs = torch.cat([inputs, inputs.new_zeros(spare, *inputs.shape[1:])])  # (M, n, d)
            side = torch.cuda.Stream()  # type: ignore[no-untyped-call]
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                self.network.decode(z, inputs)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with _uncollected(), torch.cuda.graph(graph, pool=self._pool):
                scores = self.network.decode(z, inputs)[:, -1]  # (M, 129)
        return _Graph(graph, z, inputs, scores)

    def _decide(self, lanes: list[Lane], scores: torch.Tensor, kind: str) -> torch.Tensor:
        """Each lane's choice [N] of its row of `scores` [N, classes], by the decoder with that
        lane's generator; greedy, which needs none, chooses for every lane at once."""
        if isinstance(self.decoder, Greedy):
            return self.decoder(scores, kind, lanes[0].generator)  # (N,): row by row, as alone
        chosen = [
            self.decoder(scores[i : i + 1], kind, lane.generator)[0] for i, lane in enumerate(lanes)
        ]
        return torch.stack(chosen)  # (N,)

    def _choose(
        self,
        lanes: list[Lane],
        kinds: torch.Tensor,
        arguments: Mapping[str, torch.Tensor],
        said: torch.Tensor | None,
    ) -> list[dict[str, Any] | None]:
        """Each lane's workspace action: the type, then that type's argument, by the decoder."""
        types = self._decide(lanes, kinds, "type").tolist()
        best: dict[str, list[int]] = {}  # greedy: each head's choice for every lane, at once
        if isinstance(self.decoder, Greedy):
            best = {
                name: self._decide(lanes, s, "argument").tolist() for name, s in arguments.items()
            }
        texts = [] if said is None else said.tolist()
        actions: list[dict[str, Any] | None] = []
        for i, (lane, kind) in enumerate(zip(lanes, types, strict=True)):
            value = None
            if kind < len(ARGUMENT_HEADS) and best:
                value = best[ARGUMENT_HEADS[kind]][i]
            elif kind < len(ARGUMENT_HEADS):
                scores = arguments[ARGUMENT_HEADS[kind]][i : i + 1]  # (1, classes)
                value = int(self.decoder(scores, "argument", lane.generator)[0])
            action = workspace_action(ActionTarget(kind, value), self.layout.view)
            if said is not None:
                action["utterance"] = utterance_text(texts[i])
            actions.append(action)
        return actions

    # For the search's parameter counts

    def named_parameters(self) -> list[tuple[str, torch.nn.Parameter]]:
        """Every parameter, by name."""
        return list(self.network.named_parameters())


def _cut(state: State) -> State:
    """`state` with no gradient back to the steps before, its Z and cards gathering the gradient
    that reaches them."""
    cut = state.detached()
    cut.z.requires_grad_()
    cut.cards.requires_grad_()
    return cut


def _carry(ended: State, cut: State) -> None:
    """The gradient that reached `cut`'s Z and cards carried on into the steps that gave `ended`,
    of which `cut` is the detached copy; their graph is then freed. (Only a leaf of the cut holds
    its gradient: one still joined to `ended` passed it on already.)"""
    pairs = [(ended.z, cut.z), (ended.cards, cut.cards)]
    reached = [(x, c.grad) for x, c in pairs if c.is_leaf and c.grad is not None]
    if reached:
        torch.autograd.backward([x for x, _ in reached], [g for _, g in reached])


def _steps(network: AgentNetwork, state: State, prepared: Prepared) -> tuple[torch.Tensor, State]:
    """Each prepared step remembered in turn from `state`: their Z [B, n, L, d], the state
    after."""
    latest = []
    for step in prepared.steps():
        state, read = network.remember(state, step, step.new)
        latest.append(read.z)
    return torch.stack(latest, dim=1), state


def _padded(prepared: Prepared, size: int) -> Prepared:
    """`prepared`'s stepwise fields padded to `size` steps: no new problem, no card seen, zero
    keys and values, every token allowed (so each padded step's read is finite). Their Z is
    never used: its gradient is zero. (Every stepwise field, not GRAPHED alone: a capture from a
    padded chunk steps through them all.)"""
    count = prepared.new.shape[1]
    if count == size:
        return prepared

    def pad(name: str) -> Any:
        x = getattr(prepared, name)
        extra = x.new_full((x.shape[0], size - count, *x.shape[2:]), name == "mask")
        return torch.cat([x, extra], dim=1)

    return dataclasses.replace(prepared, **{name: pad(name) for name in STEPWISE})


def _joined(parts: Sequence[Outputs]) -> Outputs:
    """Chunks' outputs joined along the steps."""
    return Outputs(
        torch.cat([p.action_type for p in parts], dim=1),  # (B, T, 6)
        {
            name: torch.cat([p.arguments[name] for p in parts], dim=1)  # (B, T, classes)
            for name in parts[0].arguments
        },
        None
        if parts[0].characters is None
        else torch.cat([p.characters for p in parts if p.characters is not None], dim=1),
        None
        if parts[0].unmasked is None
        else torch.cat([p.unmasked for p in parts if p.unmasked is not None], dim=1),
    )


def _stacked(parts: Sequence[Outputs]) -> Outputs:
    """Parts' outputs joined along the rows."""
    return Outputs(
        torch.cat([p.action_type for p in parts], dim=0),  # (B, T, 6)
        {
            name: torch.cat([p.arguments[name] for p in parts], dim=0)  # (B, T, classes)
            for name in parts[0].arguments
        },
        None
        if parts[0].characters is None
        else torch.cat([p.characters for p in parts if p.characters is not None], dim=0),
        None
        if parts[0].unmasked is None
        else torch.cat([p.unmasked for p in parts if p.unmasked is not None], dim=0),
    )


def _rows(batch: Steps, begin: int, end: int) -> Steps:
    """Episodes `begin` to `end` - 1 of `batch`, every step of each."""

    def part(tensor: torch.Tensor | None) -> torch.Tensor | None:
        return None if tensor is None else tensor[begin:end]

    return Steps(
        cells=batch.cells[begin:end],
        arm=batch.arm[begin:end],
        x=batch.x,
        y=batch.y,
        heard=part(batch.heard),
        said=part(batch.said),
        action_type=batch.action_type[begin:end],
        argument=batch.argument[begin:end],
        present=batch.present[begin:end],
        supervised=batch.supervised[begin:end],
        record_ids=batch.record_ids[begin:end],
        weight=part(batch.weight),  # (end - begin, T), or None
    )


def _slice(batch: Steps, begin: int, end: int) -> Steps:
    """Steps `begin` to `end` - 1 of every episode of `batch`."""

    def part(tensor: torch.Tensor | None) -> torch.Tensor | None:
        return None if tensor is None else tensor[:, begin:end]

    return Steps(
        cells=batch.cells[:, begin:end],
        arm=batch.arm[:, begin:end],
        x=batch.x,
        y=batch.y,
        heard=part(batch.heard),
        said=part(batch.said),
        action_type=batch.action_type[:, begin:end],
        argument=batch.argument[:, begin:end],
        present=batch.present[:, begin:end],
        supervised=batch.supervised[:, begin:end],
        record_ids=batch.record_ids,
        weight=part(batch.weight),  # (B, end - begin), or None
    )


def _masked(network: AgentNetwork, kinds: torch.Tensor) -> torch.Tensor:
    """The type scores `kinds` [N, 6] with the types `network`'s settings rule out at -inf (NoOp
    with `noop` off, Submit under `end: correct`); the same in training and acting."""
    return kinds.masked_fill(network.impossible(), -torch.inf)


def _detached(outputs: Outputs) -> Outputs:
    return Outputs(
        outputs.action_type.detach(),
        {name: scores.detach() for name, scores in outputs.arguments.items()},
        None if outputs.characters is None else outputs.characters.detach(),
        None if outputs.unmasked is None else outputs.unmasked.detach(),
    )


def _copied(plain: Any) -> Any:
    """A copy of plain data (`write_report`'s: dicts, lists, tuples, text, numbers), as
    copy.deepcopy makes it, several times faster (no memo: plain data shares nothing)."""
    if isinstance(plain, dict):
        return {key: _copied(value) for key, value in plain.items()}
    if isinstance(plain, list):
        return [_copied(value) for value in plain]
    if isinstance(plain, tuple):
        return tuple(_copied(value) for value in plain)
    return plain


def _floats(found: Losses) -> dict[str, float]:
    terms = {name: float(value.detach()) for name, value in found.terms.items()}
    return {"total": float(found.total.detach()), **terms}
