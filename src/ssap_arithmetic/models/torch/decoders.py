"""Decoders: how a model makes each choice when it acts alone.

Each choice (the action type, its argument, each character of an utterance) is made by one
decoder, a registered component named in the model's settings:

    decoding: {name: greedy}                                  # the default, and the paper's

A decoder is called with one choice's scores for N lanes, [N, C] with masked classes at -inf,
which choice it is ("type", "argument" or "character"), and the model's seeded generator, and
returns the N choices. Greedy makes a fixed checkpoint deterministic, so testing varies only by
problem. To add your own, write a class with `__call__` (and `Settings`, if it takes any) and
register it:

    decoders.register("top_k", TopK)    # then decoding: {name: top_k, settings: {k: 5}}

Decoders choose one token at a time, so strategies over whole utterances (beam search) need more.
"""

from collections.abc import Mapping
from typing import Any, Protocol

import torch
from ssapling.core import ComponentSpec, Registry

__all__ = ["Decoder", "Greedy", "decoders", "make_decoder"]


class Decoder(Protocol):
    def __call__(self, scores: torch.Tensor, kind: str, generator: torch.Generator) -> torch.Tensor:
        """The choice for each row of `scores` ([N, C], masked classes at -inf), as [N] class
        indices; `kind` is "type", "argument" or "character"."""
        ...


class Greedy:
    """The highest-scoring class; the lowest index on a tie."""

    def __call__(self, scores: torch.Tensor, kind: str, generator: torch.Generator) -> torch.Tensor:
        return scores.argmax(dim=-1)


decoders: Registry[Any] = Registry("decoder")
"""The registered decoders: greedy, and any a user adds."""
decoders.register("greedy", Greedy)


def make_decoder(entry: Mapping[str, Any]) -> Decoder:
    """The decoder a settings entry names: {name: ..., settings: {...}}.

    Raises:
        UnknownComponentError: No decoder has that name; the error lists those that do.
        ConfigError: Its settings are invalid.
    """
    decoder: Decoder = decoders.create_from(ComponentSpec.from_mapping(entry, path="decoding"))
    return decoder
