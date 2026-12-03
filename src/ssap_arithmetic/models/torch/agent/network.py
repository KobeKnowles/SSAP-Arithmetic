"""The agent's network.

One step is one decision, with no ticks, in four parts:

    perceive   the view through the grid encoder (C tokens), and under U1 the heard text through
               the text encoder; each pooled to the card it would enter STM as
    remember   Z carried (Z0 at a new problem); the view's card enters STM if the view changed or
               the problem is new, the heard card if anything was heard; Z's 2 queries read the
               newest S cards; one read over the registry's buffers (view, heard under U1,
               stm, null), each source-tagged; `wm_layers` blocks
    utterance  (U1) the text decoder's scores for the step's said slot, from Z: E[BOS] first,
               then each character before; 129 classes
    action     each visible cell attends to [Z ; U], U what was said (the said slot without its
               EOS) re-encoded and tagged own_speech; Z alone under U0; the type's and each
               argument head's scores

Training and acting run the same four, so teacher-forced training equals acting. Only `remember`
depends on earlier steps, so training runs the other three over every step of a chunk at once,
and of `remember` itself prepares what doesn't depend on Z for every step at once (`prepare`):
which cards each step reads and keeps, found on the host; the cards gathered; the source tags;
and the keys and values of every buffer's tokens but STM's read. Each step then computes only
what depends on Z.

Heard text is tagged `heard` whoever spoke: the input never shows who is in control. Every module
learns from the one objective, L_BC + λ L_TC (model.py).
"""

import dataclasses
from dataclasses import dataclass

import torch

from ssap_arithmetic.environments import PAD

from ...vocabulary import BOS, EOS
from .core import ActionModule, Core
from .memory import window
from .optimiser import initialise
from .settings import AgentSettings

__all__ = ["AgentNetwork", "Percept", "Prepared", "Read", "State", "schedule", "spoken"]


@dataclass
class Percept:
    """N steps' perception: their cells [N, H, W] and arm [N, H, W]; the view's tokens [N, C, d];
    under U1 the heard text's tokens [N, L_u, d] and which are real [N, L_u]; and the cards the
    view and the heard text would enter STM as, [N, T, d] each (heard None under U0)."""

    cells: torch.Tensor
    arm: torch.Tensor
    view: torch.Tensor
    text: torch.Tensor | None
    real: torch.Tensor | None
    view_card: torch.Tensor
    heard_card: torch.Tensor | None

    def steps(self, rows: int, count: int) -> list["Percept"]:
        """Rows x count steps, flattened row by row, as one Percept per step, each of `rows`."""

        def at(x: torch.Tensor, t: int) -> torch.Tensor:
            return x.reshape(rows, count, *x.shape[1:])[:, t]  # (rows, ...)

        def maybe(x: torch.Tensor | None, t: int) -> torch.Tensor | None:
            return None if x is None else at(x, t)

        return [
            Percept(
                at(self.cells, t),
                at(self.arm, t),
                at(self.view, t),
                maybe(self.text, t),
                maybe(self.real, t),
                at(self.view_card, t),
                maybe(self.heard_card, t),
            )
            for t in range(count)
        ]


@dataclass
class State:
    """What each of B rows carries from step to step: Z [B, L, d]; this problem's cards
    [B, N, T, d] in write order, and which are present [B, N]; and the last view's cells
    [B, H, W] and arm [B, H, W], to tell a changed view."""

    z: torch.Tensor
    cards: torch.Tensor
    present: torch.Tensor
    cells: torch.Tensor
    arm: torch.Tensor

    def detached(self) -> "State":
        """The same values with no gradient back to the steps before."""
        return State(
            self.z.detach(), self.cards.detach(), self.present, self.cells, self.arm.detach()
        )

    def kept(self, size: int) -> "State":
        """The same rows holding only the cards their window of `size` sees, oldest first, in
        min(N, `size`) slots, the absent after: a card a row's window no longer sees, it never
        sees again, so every later read is the same, over fewer slots."""
        visible, _ = window(self.present, size)  # (B, N)
        slots = min(size, visible.shape[1])
        order = torch.argsort((~visible).to(torch.uint8), dim=1, stable=True)[:, :slots]  # (B, n)
        cards = self.cards.gather(1, order[:, :, None, None].expand(-1, -1, *self.cards.shape[2:]))
        return State(self.z, cards, visible.gather(1, order), self.cells, self.arm)


STEPWISE = (
    "cells",
    "arm",
    "new",
    "cards",
    "visible",
    "age",
    "kept",
    "held",
    "entered",
    "keys",
    "values",
    "mask",
)
"""Prepared's fields that hold one entry per step."""


@dataclass
class Prepared:
    """What training's steps read besides Z, prepared for n steps of B rows at once
    (`AgentNetwork.prepare`), each field [B, n, ...]; `steps` gives each step's, [B, ...]. Per
    step: its view's cells and arm [H, W] each; whether its problem is new; the K card slots its
    STM read sees [K, T, d] (the cards kept, then its own), which are `visible` [K] and their
    `age` [K]; the S cards kept after it [S, T, d] and which are present, `held` [S]; how many
    cards it entered; and the keys and values [h, N, s] of every working-memory buffer's tokens
    with STM's read's place, tokens `stm` (start, stop), left to fill, and their `mask` [N].
    `kind` [N] gives each token's buffer."""

    cells: torch.Tensor
    arm: torch.Tensor
    new: torch.Tensor
    cards: torch.Tensor
    visible: torch.Tensor
    age: torch.Tensor
    kept: torch.Tensor
    held: torch.Tensor
    entered: torch.Tensor
    keys: torch.Tensor
    values: torch.Tensor
    mask: torch.Tensor
    kind: torch.Tensor
    stm: tuple[int, int]

    def steps(self) -> list["Prepared"]:
        """Each step's, in order. (Unbound, not indexed step by step: the backward then joins
        the steps' gradients once, rather than adding each into a whole chunk of zeros.)"""
        each = {name: getattr(self, name).unbind(1) for name in STEPWISE}
        count = self.new.shape[1]
        return [
            dataclasses.replace(self, **{name: each[name][t] for name in STEPWISE})
            for t in range(count)
        ]


def schedule(
    present: torch.Tensor, entering: torch.Tensor, first: bool, size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Which cards each of n steps reads and keeps, on the host: rows holding the cards
    `present` [B, N0] (numbered 0 to N0 - 1), each step t adding m cards, numbered N0 + j n + t
    for its j-th, of which `entering` [B, n, m] enter; `first`: step 0 begins a problem. As
    `remember` and `State.kept` would: each step reads the cards kept, then its own, in K =
    max(S, N0) + m slots (absent after), where its window of `size` sees them; then keeps them
    with `State.kept`. The numbers [B, n, K] it reads, which are visible [B, n, K] and their age
    [B, n, K]; the numbers [B, n, S] it keeps, and which are present [B, n, S]."""
    rows, count, m = entering.shape
    start = present.shape[1]
    slots = max(size, start) + m
    none = torch.empty(0)
    held = State(
        none, torch.arange(start).expand(rows, start)[:, :, None, None], present, none, none
    )
    found: list[list[torch.Tensor]] = [[], [], [], [], []]
    for t in range(count):
        own = (start + torch.arange(m) * count + t).expand(rows, m)  # (B, m)
        numbers = torch.cat([held.cards[:, :, 0, 0], own], dim=1)  # (B, N)
        flags = torch.cat([held.present & (t > 0 or not first), entering[:, t]], dim=1)  # (B, N)
        pad = slots - numbers.shape[1]
        numbers = torch.cat([numbers, numbers.new_zeros(rows, pad)], dim=1)  # (B, K)
        flags = torch.cat([flags, flags.new_zeros(rows, pad)], dim=1)  # (B, K): absent after
        visible, age = window(flags, size)  # (B, K), (B, K)
        held = State(none, numbers[:, :, None, None], flags, none, none).kept(size)
        step = (numbers, visible, age, held.cards[:, :, 0, 0], held.present)
        for into, x in zip(found, step, strict=True):
            into.append(x)
    numbers, visible, age, kept, keeps = (torch.stack(x, dim=1) for x in found)
    return numbers, visible, age, kept, keeps


@dataclass
class Read:
    """What one step's read gave: the new Z [B, L, d], each buffer's share of the read
    [B, buffers], the STM reader's attention [B, Q, N + 1], the blank's last, and how many cards
    each row entered [B]."""

    z: torch.Tensor
    shares: torch.Tensor
    stm: torch.Tensor
    entered: torch.Tensor


def spoken(said: torch.Tensor) -> torch.Tensor:
    """What the action module hears of said slots [B, L_u + 1]: the characters before EOS, then
    PAD [B, L_u]."""
    characters = said[:, :-1]  # (B, L_u)
    return characters.masked_fill(characters == EOS, PAD)  # (B, L_u)


class AgentNetwork(Core):
    """The core, and the action module conditioned on [Z ; U]."""

    def __init__(self, settings: AgentSettings) -> None:
        super().__init__(settings)
        self.action_module = ActionModule(settings.d, settings.heads, settings.action_layers)
        initialise(self)

    # Perceive

    def perceive(
        self,
        cells: torch.Tensor,
        arm: torch.Tensor,
        x: torch.Tensor,
        y: torch.Tensor,
        heard: torch.Tensor | None,
    ) -> Percept:
        """N steps' perception, from their `cells` [N, H, W] and `arm` [N, H, W], the offsets `x`
        and `y` [H, W], and under U1 what was heard, `heard` [N, L_u]."""
        _, view = self.grid(self.table(cells), arm, x, y)  # (N, C, d)
        everywhere = torch.ones(view.shape[:2], dtype=torch.bool, device=view.device)  # (N, C)
        view_card = self.cards(view, everywhere, "grid", self.sources, "view")  # (N, T, d)
        if heard is None:
            return Percept(cells, arm, view, None, None, view_card, None)
        text, real = self.encode_text(heard)  # (N, L_u, d), (N, L_u)
        keys = real.clone()  # (N, L_u): an empty utterance's card is pooled, never present
        keys[:, 0] = True
        heard_card = self.cards(text, keys, "text", self.sources, "heard")  # (N, T, d)
        return Percept(cells, arm, view, text, real, view_card, heard_card)

    # Remember

    def start(self, rows: int) -> State:
        """`rows` rows before their first step: Z0, no cards, no view yet."""
        chosen = self.settings
        device = self.table.weight.device
        tokens, d = chosen.card_tokens, chosen.d
        size = (rows, chosen.height, chosen.width)
        return State(
            z=self.memory.initial(rows),  # (B, L, d)
            cards=torch.zeros(rows, 0, tokens, d, device=device),  # (B, 0, T, d)
            present=torch.zeros(rows, 0, dtype=torch.bool, device=device),  # (B, 0)
            cells=torch.full(size, -1, dtype=torch.long, device=device),  # (B, H, W): no view
            arm=torch.zeros(size, device=device),  # (B, H, W)
        )

    def prepare(
        self, state: State, percept: Percept, rows: int, count: int, first: bool
    ) -> Prepared:
        """What `count` steps of `rows` rows from `state` read besides Z, their `percept`
        flattened row by row; `first`: the first step begins a problem. The cards each step reads
        and keeps are found on the host, with one wait for it."""
        chosen, device = self.settings, percept.view.device
        d = chosen.d

        def stepped(x: torch.Tensor) -> torch.Tensor:
            return x.reshape(rows, count, *x.shape[1:])  # (B, n, ...)

        cells, arm = stepped(percept.cells), stepped(percept.arm)  # (B, n, H, W) each
        before_cells = torch.cat([state.cells[:, None], cells[:, :-1]], dim=1)  # (B, n, H, W)
        before_arm = torch.cat([state.arm[:, None], arm[:, :-1]], dim=1)  # (B, n, H, W)
        moved = (cells != before_cells).flatten(2).any(2)  # (B, n)
        moved = moved | (arm != before_arm).flatten(2).any(2)  # (B, n)
        new = torch.zeros(rows, count, dtype=torch.bool, device=device)  # (B, n)
        new[:, 0] = first
        entering = [moved | new]
        own = [stepped(percept.view_card)]  # (B, n, T, d)
        if percept.heard_card is not None and percept.real is not None:
            entering.append(stepped(percept.real.any(1)))  # (B, n)
            own.append(stepped(percept.heard_card))  # (B, n, T, d)
        enters = torch.stack(entering, dim=-1)  # (B, n, m)
        found = schedule(state.present.cpu(), enters.cpu(), first, chosen.stm_context)
        numbers, visible, age, kept, held = (x.to(device) for x in found)
        pool = torch.cat([state.cards, *own], dim=1)  # (B, N0 + m n, T, d): numbered in order
        at = torch.arange(rows, device=device)[:, None, None]  # (B, 1, 1)
        flat = rows * count

        def real(n: int) -> torch.Tensor:
            return torch.ones(flat, n, dtype=torch.bool, device=device)  # (B n, n)

        stm = self.registry.buffers["stm"].tokens
        buffers = {"view": (self.sources.tag(percept.view, "view"), real(percept.view.shape[1]))}
        if percept.text is not None and percept.real is not None:
            buffers["heard"] = (self.sources.tag(percept.text, "heard"), percept.real)
        buffers["stm"] = (percept.view.new_zeros(flat, stm, d), real(stm))  # filled at each step
        buffers["null"] = (self.sources.tag(self.memory.null_token(flat), "null"), real(1))
        memory, mask, kind = self.registry.join(buffers)  # (B n, N, d), (B n, N), (N,)
        keys, values = self.memory.read.project(memory)  # (B n, h, N, s) each
        names = list(self.registry.buffers)
        begin = sum(self.registry.buffers[name].tokens for name in names[: names.index("stm")])
        return Prepared(
            cells=cells,
            arm=arm,
            new=new,
            cards=pool[at, numbers],  # (B, n, K, T, d)
            visible=visible,  # (B, n, K)
            age=age,  # (B, n, K)
            kept=pool[at, kept],  # (B, n, S, T, d)
            held=held,  # (B, n, S)
            entered=enters.sum(-1),  # (B, n)
            keys=stepped(keys),  # (B, n, h, N, s)
            values=stepped(values),  # (B, n, h, N, s)
            mask=stepped(mask),  # (B, n, N)
            kind=kind,
            stm=(begin, begin + stm),
        )

    def remember(
        self, state: State, percept: Percept | Prepared, new_problem: torch.Tensor
    ) -> tuple[State, Read]:
        """One step of B rows from `state`: STM's new cards, Z carried (Z0 where `new_problem`
        [B]), STM read, and working memory's one read and blocks; the next state and the read.
        A training step comes `prepare`d (`Prepared`): only what depends on Z is left, and the
        next state holds the cards kept."""
        if isinstance(percept, Prepared):
            return self._recall(state, percept, new_problem)
        rows = percept.view.shape[0]
        device = percept.view.device
        moved = (percept.cells != state.cells).flatten(1).any(1)  # (B,)
        moved = moved | (percept.arm != state.arm).flatten(1).any(1)  # (B,)
        parts = [state.cards, percept.view_card[:, None]]
        flags = [state.present & ~new_problem[:, None], (moved | new_problem)[:, None]]
        if percept.heard_card is not None and percept.real is not None:
            parts.append(percept.heard_card[:, None])
            flags.append(percept.real.any(1)[:, None])
        cards = torch.cat(parts, dim=1)  # (B, N, T, d)
        present = torch.cat(flags, dim=1)  # (B, N)
        visible, age = window(present, self.settings.stm_context)  # (B, N), (B, N)
        seen = visible.any(0)  # (N,): a card no row sees now, no row sees again
        first = int((~seen).long().cumprod(0).sum())  # the cards before the first seen; one wait
        cards, present = cards[:, first:], present[:, first:]  # (B, N', T, d), (B, N')
        z = self.memory.carry(state.z, new_problem)  # (B, L, d)
        query = self.memory.queries(z)["stm_query"]  # (B, Q, d)
        read, attention = self.reader(query, cards, visible[:, first:], age[:, first:])

        def real(n: int) -> torch.Tensor:
            return torch.ones(rows, n, dtype=torch.bool, device=device)  # (B, n)

        buffers = {"view": (self.sources.tag(percept.view, "view"), real(percept.view.shape[1]))}
        if percept.text is not None and percept.real is not None:
            buffers["heard"] = (self.sources.tag(percept.text, "heard"), percept.real)
        buffers["stm"] = (self.sources.tag(read, "stm"), real(read.shape[1]))
        buffers["null"] = (self.sources.tag(self.memory.null_token(rows), "null"), real(1))
        z, shares = self.memory.tick(z, buffers)  # (B, L, d), (B, buffers)
        after = State(z, cards, present, percept.cells, percept.arm)
        entered = torch.cat(flags[1:], dim=1).sum(1)  # (B,): the step's new cards
        return after, Read(z, shares, attention, entered)

    def _recall(
        self, state: State, step: Prepared, new_problem: torch.Tensor
    ) -> tuple[State, Read]:
        """`remember` of a prepared step: Z carried, STM read, its keys and values put in their
        place among the rest, working memory's read and blocks."""
        z = self.memory.carry(state.z, new_problem)  # (B, L, d)
        query = self.memory.queries(z)["stm_query"]  # (B, Q, d)
        read, attention = self.reader(query, step.cards, step.visible, step.age)
        k, v = self.memory.read.project(self.sources.tag(read, "stm"))  # (B, h, Q T, s) each
        begin, end = step.stm
        keys = torch.cat([step.keys[:, :, :begin], k, step.keys[:, :, end:]], dim=2)
        values = torch.cat([step.values[:, :, :begin], v, step.values[:, :, end:]], dim=2)
        z, shares = self.memory.think(z, (keys, values), step.mask, step.kind)  # (B, L, d)
        after = State(z, step.kept, step.held, step.cells, step.arm)
        return after, Read(z, shares, attention, step.entered)

    # Say

    def utterance(self, z: torch.Tensor, said: torch.Tensor) -> torch.Tensor:
        """The decoder's scores [B, L_u + 1, 129] for each position of said slots `said`
        [B, L_u + 1], teacher-forced: position 0 reads E[BOS], position j said[j - 1]."""
        start = self.table.weight[BOS].expand(said.shape[0], 1, -1)  # (B, 1, d)
        x = torch.cat([start, self.table(said[:, :-1])], dim=1)  # (B, L_u + 1, d)
        return self.decode(z, x)

    # Act

    def action(
        self, z: torch.Tensor, view: torch.Tensor, utterance: torch.Tensor | None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """The type's scores [B, 6], before any mask, and each argument head's: the view's tokens
        `view` [B, C, d] attending to Z [B, L, d] and, under U1, the step's `utterance` [B, L_u]
        (`spoken`). The model masks the types `impossible` rules out."""
        rows, latents = z.shape[0], z.shape[1]
        mask = torch.ones(rows, latents, dtype=torch.bool, device=z.device)  # (B, L)
        condition = z
        if utterance is not None:
            u, real = self.encode_text(utterance)  # (B, L_u, d), (B, L_u)
            condition = torch.cat([z, self.sources.tag(u, "own_speech")], dim=1)  # (B, L+L_u, d)
            mask = torch.cat([mask, real], dim=1)  # (B, L + L_u)
        kinds, arguments = self.action_module(view, condition, mask)
        return kinds, arguments  # (B, 6)
