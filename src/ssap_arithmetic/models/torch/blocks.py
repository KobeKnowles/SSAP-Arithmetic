"""LLaMA-style blocks, used by the agent.

Each block normalises with RMSNorm before attention and before its SwiGLU MLP; rotary positions on
queries and keys; no biases; no dropout. Attention is PyTorch's `scaled_dot_product_attention`
with an explicit boolean mask (True: may attend). `Block` computes its two halves in turn
(`project`, then `finish`).

For the agent: `Attention`, queries over any context (self-attention when the context
is the queries, with rotary positions); `SwiGLU`; `DecoderBlock`, causal self-attention, then
cross-attention to a memory, then SwiGLU; and `Pool`, n learned queries attending to a token set,
with one query set per kind if asked. Every mask is boolean, True = may attend (a real token).
"""

import math

import torch
from torch import nn
from torch.nn import functional

__all__ = [
    "Attention",
    "Block",
    "DecoderBlock",
    "Pool",
    "RMSNorm",
    "SwiGLU",
    "attend",
    "rotate",
]


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wide = x.to(_at_least_float32(x.dtype))  # fp16 and bf16 normalise in fp32; fp64 stays
        scaled = wide * torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + self.eps)
        return scaled.to(x.dtype) * self.weight


def rotate(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """`x` [B, heads, N, size] with rotary positions `positions` [B, N] applied (halves rotated)."""
    half = x.shape[-1] // 2
    wide = _at_least_float32(x.dtype)  # the angles in fp32, or fp64 for fp64
    frequencies = 10_000 ** (-torch.arange(half, device=x.device, dtype=wide) / half)
    angles = positions[:, None, :, None].to(wide) * frequencies
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    first, second = x[..., :half], x[..., half:]
    return torch.cat([first * cos - second * sin, first * sin + second * cos], dim=-1)


def _at_least_float32(dtype: torch.dtype) -> torch.dtype:
    return torch.promote_types(dtype, torch.float32)


class Block(nn.Module):
    def __init__(self, d_model: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.attention_norm = RMSNorm(d_model)
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.output = nn.Linear(d_model, d_model, bias=False)
        hidden = 8 * math.ceil(8 * d_model / 3 / 8)  # SwiGLU's 8/3 d, a multiple of 8
        self.mlp_norm = RMSNorm(d_model)
        self.gate = nn.Linear(d_model, hidden, bias=False)
        self.up = nn.Linear(d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)

    def project(
        self, x: torch.Tensor, positions: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The queries, keys and values of `x` [B, N, d], each [B, heads, N, size], queries and
        keys rotated to `positions` [B, N]; None: not rotated, as at position 0 (whose rotation
        is the identity: cos 0 = 1, sin 0 = 0)."""
        normed = self.attention_norm(x)
        q, k, v = (self._split(layer(normed)) for layer in (self.query, self.key, self.value))
        if positions is None:
            return q, k, v
        return rotate(q, positions), rotate(k, positions), v

    def finish(self, x: torch.Tensor, attended: torch.Tensor) -> torch.Tensor:
        """`x` after its attention output `attended` [B, heads, N, size] and the MLP."""
        b, _, n, _ = attended.shape
        x = x + self.output(attended.transpose(1, 2).reshape(b, n, -1))
        normed = self.mlp_norm(x)
        mlp: torch.Tensor = self.down(functional.silu(self.gate(normed)) * self.up(normed))
        return x + mlp

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Self-attention over `x` [B, N, d] at `positions` [B, N] (None: no positions, as for
        working memory's latents), where `mask` [B, N, N] allows (None: everywhere); then the
        MLP."""
        b, n, _ = x.shape
        if mask is None:
            mask = torch.ones(b, n, n, dtype=torch.bool, device=x.device)  # (B, N, N)
        q, k, v = self.project(x, positions)  # (B, h, N, s) each
        return self.finish(x, attend(q, k, v, mask))  # (B, N, d)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        return x.reshape(b, n, self.heads, d // self.heads).transpose(1, 2)


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Attention of queries `q` over keys `k` and values `v`, where `mask` [B, Nq, Nk] allows."""
    attended: torch.Tensor = functional.scaled_dot_product_attention(
        q, k, v, attn_mask=mask[:, None]
    )
    return attended


class Attention(nn.Module):
    """Multi-head attention of queries `x` over a context."""

    def __init__(self, d_model: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.output = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        causal: bool = False,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`x` [B, Nq, d] attending to `context` [B, Nk, d] where `mask` [B, Nk] is True (None:
        every key); `causal` lets query i see keys up to i; `positions` [B, N] rotates queries and
        keys (self-attention, Nq = Nk). Every query must be allowed at least one key."""
        b, nq, d = x.shape
        nk = context.shape[1]
        size = d // self.heads
        q = self.query(x).reshape(b, nq, self.heads, size).transpose(1, 2)  # (B, h, Nq, s)
        k = self.key(context).reshape(b, nk, self.heads, size).transpose(1, 2)  # (B, h, Nk, s)
        v = self.value(context).reshape(b, nk, self.heads, size).transpose(1, 2)  # (B, h, Nk, s)
        if positions is not None:
            q, k = rotate(q, positions), rotate(k, positions)  # (B, h, N, s)
        allowed = torch.ones(b, nq, nk, dtype=torch.bool, device=x.device)  # (B, Nq, Nk)
        if mask is not None:
            allowed = allowed & mask[:, None, :]  # (B, Nq, Nk)
        if causal:
            ones = torch.ones(nq, nk, dtype=torch.bool, device=x.device)  # (Nq, Nk)
            allowed = allowed & ones.tril()[None]  # (B, Nq, Nk)
        out = attend(q, k, v, allowed)  # (B, h, Nq, s)
        result: torch.Tensor = self.output(out.transpose(1, 2).reshape(b, nq, d))  # (B, Nq, d)
        return result


class SwiGLU(nn.Module):
    """The MLP, as `Block`'s: down(silu(gate(x)) * up(x)), its hidden width 8/3 d rounded up to
    a multiple of 8."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        hidden = 8 * math.ceil(8 * d_model / 3 / 8)
        self.gate = nn.Linear(d_model, hidden, bias=False)
        self.up = nn.Linear(d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.down(functional.silu(self.gate(x)) * self.up(x))  # (..., d)
        return out


class DecoderBlock(nn.Module):
    """Causal self-attention with rotary positions, cross-attention to a memory, then SwiGLU, each
    after RMSNorm and each residual."""

    def __init__(self, d_model: int, heads: int) -> None:
        super().__init__()
        self.self_norm = RMSNorm(d_model)
        self.self_attention = Attention(d_model, heads)
        self.cross_norm = RMSNorm(d_model)
        self.memory_norm = RMSNorm(d_model)
        self.cross_attention = Attention(d_model, heads)
        self.mlp_norm = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model)

    def forward(
        self, x: torch.Tensor, memory: torch.Tensor, memory_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """`x` [B, T, d] at positions 0 to T - 1, reading `memory` [B, M, d] where `memory_mask`
        [B, M] is True (None: all of it)."""
        positions = torch.arange(x.shape[1], device=x.device).expand(x.shape[0], -1)  # (B, T)
        h = self.self_norm(x)  # (B, T, d)
        x = x + self.self_attention(h, h, causal=True, positions=positions)  # (B, T, d)
        x = x + self.cross_attention(
            self.cross_norm(x), self.memory_norm(memory), memory_mask
        )  # (B, T, d)
        out: torch.Tensor = x + self.mlp(self.mlp_norm(x))  # (B, T, d)
        return out


class Pool(nn.Module):
    """n learned queries read a token set: n tokens out per row; with `kinds` > 1, each row picks
    its own query set."""

    def __init__(self, d_model: int, heads: int, n: int, kinds: int = 1) -> None:
        super().__init__()
        self.queries = nn.Parameter(torch.randn(kinds, n, d_model) * 0.02)  # (kinds, n, d)
        self.norm = RMSNorm(d_model)
        self.attention = Attention(d_model, heads)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None, kind: torch.Tensor | None = None
    ) -> torch.Tensor:
        """`x` [B, N, d], `mask` [B, N] True for a real token (at least one per row), `kind` [B]
        each row's query set (None: set 0); [B, n, d]."""
        b = x.shape[0]
        queries = (
            self.queries[0].expand(b, -1, -1) if kind is None else self.queries[kind]
        )  # (B, n, d)
        out: torch.Tensor = queries + self.attention(queries, self.norm(x), mask)  # (B, n, d)
        return out
