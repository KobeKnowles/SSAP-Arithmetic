"""The buffer registry: working memory's input buffers by name, in reading order, each with its
origin and its tokens (every token d wide), and its outputs. The read is built from it, and
every tick checks each buffer against it, so a misshapen buffer is named, never read into
another buffer's tokens.

The buffers are view C, heard L_u (U1 only), stm Q x 4 and null 1; the output is stm_query Q.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from .settings import AgentSettings

__all__ = ["Buffer", "Registry", "registry"]


@dataclass(frozen=True)
class Buffer:
    """A buffer: the module that fills it, and its tokens."""

    origin: str
    tokens: int


@dataclass(frozen=True)
class Registry:
    """Working memory's buffers and outputs, each in order, every token `width` (d) wide."""

    buffers: Mapping[str, Buffer]
    outputs: Mapping[str, Buffer]
    width: int

    def join(
        self, parts: Mapping[str, tuple[torch.Tensor, torch.Tensor]]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Every buffer's tokens [B, n, d] and mask [B, n] (True: a real token), in the registry's
        order: the tokens [B, N, d], the mask [B, N] and each token's buffer index [N].

        Raises:
            ValueError: A buffer is missing, extra, or not its declared shape; the error names it
                and its origin.
        """
        extra = [name for name in parts if name not in self.buffers]
        if extra:
            raise ValueError(f"buffers {', '.join(extra)} aren't in the registry")
        tokens, masks, kinds = [], [], []
        for index, (name, buffer) in enumerate(self.buffers.items()):
            if name not in parts:
                raise ValueError(f"buffer {name!r} (from {buffer.origin}) is missing")
            x, mask = parts[name]
            if x.shape[1:] != (buffer.tokens, self.width) or mask.shape != x.shape[:2]:
                raise ValueError(
                    f"buffer {name!r} (from {buffer.origin}): {buffer.tokens} tokens of "
                    f"{self.width} declared, given {tuple(x.shape[1:])} (mask {tuple(mask.shape)})"
                )
            tokens.append(x)
            masks.append(mask)
            kinds.append(torch.full((buffer.tokens,), index, dtype=torch.long, device=x.device))
        joined = torch.cat(tokens, dim=1)  # (B, N, d)
        return joined, torch.cat(masks, dim=1), torch.cat(kinds)  # (B, N), (N,)


def registry(settings: AgentSettings) -> Registry:
    """The registry of `settings` (module docstring)."""
    buffers = {"view": Buffer("perception's grid encoder", settings.cells)}
    if settings.max_utterance_length is not None:
        buffers["heard"] = Buffer("perception's text encoder", settings.max_utterance_length)
    buffers |= {
        "stm": Buffer("working memory's STM read", settings.stm_queries * settings.card_tokens),
        "null": Buffer("working memory's null token", 1),
    }
    outputs = {"stm_query": Buffer("STM", settings.stm_queries)}
    return Registry(buffers, outputs, settings.d)
