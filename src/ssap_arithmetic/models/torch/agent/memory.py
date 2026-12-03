"""Short-term memory and working memory.

**Short-term memory** holds the stream's items as cards: a changed view and a heard utterance,
each pooled to 4 tokens by its kind's queries and tagged with its source. Working memory
reads the cards in its window with its STM queries; scores fall with a card's age, and a learned
blank card, which reads zero, takes the weight when nothing in the window is worth reading. STM has
no loss of its own: its pooler and reader learn through the losses downstream.

**Working memory** is Z, `latents` tokens without positions. Between decisions Z is carried,
Z <- g * Z + (1 - g) * Z0 with g = sigmoid(W_g Z), and restarts at Z0 at a new problem. A tick
reads every registry buffer in one cross-attention, each token's score plus its buffer's learned
bias (so the view's many tokens don't win by count), then runs its self-attention blocks. The read
is written out by hand so it also returns each buffer's share of the attention, for the step
report. Each tick starts from STM's queries, computed from the current Z.
"""

import math
from collections.abc import Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional

from ..blocks import Block, Pool, RMSNorm
from .registry import Registry
from .settings import AgentSettings
from .sources import Sources

__all__ = ["KINDS", "Cards", "STMReader", "WorkingMemory", "window"]

KINDS = ("text", "grid")
"""The kinds of stream item, each pooled by its own queries."""


class Cards(nn.Module):
    """Stream items to cards: `tokens` learned queries per kind."""

    def __init__(self, d_model: int, heads: int, tokens: int) -> None:
        super().__init__()
        self.pool = Pool(d_model, heads, tokens, kinds=len(KINDS))

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        kind: str,
        sources: Sources,
        source: str | Sequence[str],
    ) -> torch.Tensor:
        """Cards [B, tokens, d] of items `x` [B, N, d] (`mask` [B, N] True for a real token, at
        least one per row) of one kind, tagged with `source` (one, or one per row)."""
        index = torch.full((x.shape[0],), KINDS.index(kind), device=x.device)  # (B,)
        return sources.tag(self.pool(x, mask, index), source)  # (B, tokens, d)


def window(present: torch.Tensor, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Which cards a read sees: the newest `size` of the `present` ones [B, N] (in write order,
    oldest first); and each card's age [B, N] float, the number of present cards newer than it
    (0 for the newest)."""
    flags = present.long()  # (B, N)
    newer = flags.flip(1).cumsum(1).flip(1) - flags  # (B, N): present cards after each
    return present & (newer < size), newer.float()  # (B, N), (B, N)


class STMReader(nn.Module):
    """Working memory's queries over the cards in the window and a blank card."""

    def __init__(self, d_model: int, queries: int) -> None:
        super().__init__()
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.blank_key = nn.Parameter(torch.zeros(d_model))  # (d,)
        self.slope = nn.Parameter(torch.zeros(queries))  # (Q,): gamma, one per query

    def forward(
        self, q: torch.Tensor, cards: torch.Tensor, visible: torch.Tensor, age: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Queries `q` [B, Q, d] over `cards` [B, N, T, d] where `visible` [B, N], aged `age`
        [B, N]: the read [B, Q * T, d] and the attention [B, Q, N + 1], the blank's last."""
        b, n, t, d = cards.shape
        queries = q.shape[1]
        keys = self.key(cards.mean(2))  # (B, N, d)
        scores = q @ keys.transpose(1, 2) / math.sqrt(d)  # (B, Q, N)
        recency = functional.softplus(self.slope).reshape(1, queries, 1) * age[:, None, :]
        scores = (scores - recency).masked_fill(~visible[:, None, :], -math.inf)  # (B, Q, N)
        blank = (q @ self.blank_key) / math.sqrt(d)  # (B, Q)
        attention = functional.softmax(torch.cat([scores, blank[..., None]], dim=-1), dim=-1)
        flat = cards.reshape(b, n, t * d)  # (B, N, T * d)
        read = (attention[..., :n] @ flat).reshape(b, queries * t, d)  # (B, Q * T, d)
        return read, attention  # (B, Q * T, d), (B, Q, N + 1)


class BufferRead(nn.Module):
    """One multi-head cross-attention from Z over every buffer's tokens, each score plus its
    buffer's learned bias; also each buffer's share of the attention."""

    def __init__(self, d_model: int, heads: int, buffers: int) -> None:
        super().__init__()
        self.heads = heads
        self.z_norm = RMSNorm(d_model)
        self.memory_norm = RMSNorm(d_model)
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.output = nn.Linear(d_model, d_model, bias=False)
        self.bias = nn.Parameter(torch.zeros(buffers))  # (buffers,): one per registry buffer

    def project(self, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The keys and values [B, h, N, s] of `memory` [B, N, d], token by token (training
        projects the tokens that don't depend on Z for every step of a chunk at once)."""
        b, n, d = memory.shape
        size = d // self.heads
        m = self.memory_norm(memory)  # (B, N, d)
        k = self.key(m).reshape(b, n, self.heads, size).transpose(1, 2)  # (B, h, N, s)
        v = self.value(m).reshape(b, n, self.heads, size).transpose(1, 2)  # (B, h, N, s)
        return k, v

    def forward(
        self,
        z: torch.Tensor,
        memory: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        mask: torch.Tensor,
        kind: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`z` [B, L, d] reading `memory` [B, N, d] (or its keys and values, `project`'s) where
        `mask` [B, N], each token of buffer `kind` [N]: the read [B, L, d] and each buffer's share
        [B, buffers], summing to 1."""
        b, latents, d = z.shape
        size = d // self.heads
        q = self.query(self.z_norm(z)).reshape(b, latents, self.heads, size).transpose(1, 2)
        k, v = self.project(memory) if isinstance(memory, torch.Tensor) else memory
        n = k.shape[2]
        scores = q @ k.transpose(-1, -2) / math.sqrt(size)  # (B, h, L, N)
        scores = scores + self.bias[kind].reshape(1, 1, 1, n)  # (B, h, L, N)
        scores = scores.masked_fill(~mask[:, None, None, :], -math.inf)  # (B, h, L, N)
        attention = functional.softmax(scores, dim=-1)  # (B, h, L, N)
        out = (attention @ v).transpose(1, 2).reshape(b, latents, d)  # (B, L, d)
        per_token = attention.mean(dim=(1, 2))  # (B, N)
        # Summed through a mask, not index_add: a GPU's atomic adds would change the shares'
        # last bits from run to run. Not one_hot: it waits for the host.
        buffers = torch.arange(self.bias.numel(), device=kind.device)  # (buffers,)
        member = (kind[:, None] == buffers).to(per_token.dtype)  # (N, buffers)
        share = (per_token[:, :, None] * member).sum(1)  # (B, buffers)
        read: torch.Tensor = self.output(out)  # (B, L, d)
        return read, share  # (B, L, d), (B, buffers)


class WorkingMemory(nn.Module):
    """Z, its carry, its tick and its queries."""

    def __init__(self, settings: AgentSettings, registry: Registry) -> None:
        super().__init__()
        d = settings.d
        self.registry = registry
        self.z0 = nn.Parameter(torch.randn(settings.latents, d) * 0.02)  # (L, d)
        self.null = nn.Parameter(torch.randn(1, d) * 0.02)  # (1, d)
        self.gate = nn.Linear(d, d)  # g = sigmoid(W_g Z), element-wise
        self.read = BufferRead(d, settings.heads, len(registry.buffers))
        self.layers = nn.ModuleList(Block(d, settings.heads) for _ in range(settings.wm_layers))
        self.stm_query = Pool(d, settings.heads, registry.outputs["stm_query"].tokens)

    def initial(self, rows: int) -> torch.Tensor:
        """Z0 for `rows` rows [B, L, d]."""
        return self.z0[None].expand(rows, -1, -1).clone()  # (B, L, d)

    def null_token(self, rows: int) -> torch.Tensor:
        """The null buffer's token [B, 1, d]."""
        return self.null[None].expand(rows, -1, -1)  # (B, 1, d)

    def carry(self, z: torch.Tensor, new_problem: torch.Tensor) -> torch.Tensor:
        """`z` [B, L, d] carried to the next decision; Z0 where `new_problem` [B]."""
        g = torch.sigmoid(self.gate(z))  # (B, L, d)
        z0 = self.z0[None]  # (1, L, d)
        kept = g * z + (1 - g) * z0  # (B, L, d)
        return torch.where(new_problem[:, None, None], z0.expand_as(z), kept)  # (B, L, d)

    def queries(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """The registry's outputs from the current `z` [B, L, d], each [B, n, d]."""
        return {"stm_query": self.stm_query(z)}  # (B, Q, d)

    def tick(
        self, z: torch.Tensor, parts: Mapping[str, tuple[torch.Tensor, torch.Tensor]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One tick: `z` [B, L, d] reads every buffer of `parts` (name: tokens [B, n, d], mask
        [B, n]), joined and checked by the registry, then its blocks; the new Z [B, L, d] and each
        buffer's share [B, buffers]."""
        memory, mask, kind = self.registry.join(parts)  # (B, N, d), (B, N), (N,)
        return self.think(z, memory, mask, kind)

    def think(
        self,
        z: torch.Tensor,
        memory: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        mask: torch.Tensor,
        kind: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """A tick's read of the joined buffers `memory` [B, N, d] (or their keys and values)
        where `mask` [B, N], each token of buffer `kind` [N], then its blocks; as `tick`."""
        read, share = self.read(z, memory, mask, kind)  # (B, L, d), (B, buffers)
        z = z + read  # (B, L, d)
        for layer in self.layers:
            z = layer(z)  # (B, L, d): latents have no positions
        return z, share
