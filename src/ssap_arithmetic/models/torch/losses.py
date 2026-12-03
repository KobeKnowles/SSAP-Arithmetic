"""The losses, as named, weighted terms.

L = Σ_k w_k L_k. The terms are L_BC, the action loss, and L_TC, the utterance loss, with weights
1 and λ (the weight of the utterance loss):
- **L_BC**: at each present, supervised step, the cross-entropy of the target's action type, plus
  that of the argument head for that type only (none for Erase, Submit and NoOp); averaged over
  those steps. Given the type scores before any mask (`Outputs.unmasked`), each step's target type
  is scored by them, so no mask masks a step's own target.
- **L_TC** (U1 only): at each present, supervised step, the cross-entropy of every said-slot target
  up to and including EOS, each predicted from the position before it (BOS for the first);
  averaged over those characters. PAD is never a target.

Each step has a weight (`Steps.weight`, 1 unless given), and each
average is weighted: Σ w·l / Σ w over the term's positions, each of a step's characters taking
the step's weight, and 0 where the weights sum to 0. With every weight 1 these are the plain
averages above.

Each term is also given per episode, over that episode's own steps or characters, so training
can log a loss per episode: weighted by those sums of weights, they average to the batch's.
Losses are computed in fp32, whatever precision the scores were computed in.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch.nn import functional

from ssap_arithmetic.environments import PAD

from ..vocabulary import ACTION_TYPES, EOS
from .collation import Steps

__all__ = [
    "ARGUMENT_HEADS",
    "EOS_CLASS",
    "Losses",
    "Outputs",
    "character_classes",
    "counts",
    "losses",
]

ARGUMENT_HEADS = ("move_body", "move_arm", "write")
"""The action types that take an argument, each predicted by its own head of that name."""

EOS_CLASS = 128
"""EOS's class in the character head, after the 128 ASCII characters."""


@dataclass
class Outputs:
    """A model's scores for a batch of steps, teacher-forced.

    Attributes:
        action_type: [B, T, 6]: the six types in the paper's order, NoOp at -inf where it is off.
        arguments: Each argument head's scores, [B, T, classes]: move_body 8 directions, move_arm
            the H * W visible cells, write the 128 ASCII symbols.
        characters: [B, T, L_u + 1, 129]: position j's scores for said[j] (0-127 ASCII, 128 EOS);
            None under U0.
        unmasked: [B, T, 6]: the type scores before any mask (the types the settings rule
            out), from which L_BC scores each step's target type; None: as masked.
    """

    action_type: torch.Tensor
    arguments: Mapping[str, torch.Tensor]
    characters: torch.Tensor | None
    unmasked: torch.Tensor | None = None


@dataclass
class Losses:
    """The losses of a batch.

    Attributes:
        total: Σ w_k L_k.
        terms: Each term: "bc", and "tc" under U1.
        per_episode: Each term for each episode, [B], before averaging over the batch.
    """

    total: torch.Tensor
    terms: dict[str, torch.Tensor]
    per_episode: dict[str, torch.Tensor]


def character_classes(tokens: torch.Tensor) -> torch.Tensor:
    """The character head's class of each token: ASCII as itself, EOS 128, and -100 (no target)
    for PAD."""
    classes = tokens.clone()
    classes[tokens == EOS] = EOS_CLASS
    classes[tokens == PAD] = -100
    return classes


def counts(steps: Steps) -> dict[str, torch.Tensor]:
    """What each term averages over: the sum of the weights of the present, supervised steps for
    L_BC, and of their said-slot targets (never PAD), each at its step's weight, for L_TC, under
    U1. With every weight 1, these are the numbers of those positions."""
    counted = steps.present & steps.supervised  # (B, T)
    weight = torch.where(counted, _step_weights(steps), 0.0)  # (B, T)
    found = {"bc": weight.sum()}
    if steps.said is not None:
        found["tc"] = (weight[..., None] * (steps.said != PAD)).sum()
    return found


def losses(
    outputs: Outputs,
    steps: Steps,
    weights: Mapping[str, float],
    *,
    denominators: Mapping[str, torch.Tensor] | None = None,
) -> Losses:
    """The named losses of `outputs` against the targets in `steps`, and their weighted total.
    `weights` gives each term's weight (bc and tc); a term the batch doesn't have (tc under U0)
    is left out.

    With `denominators` (another batch's `counts`), each term is this batch's weighted sum over
    those counts instead of its own: so the losses of the parts of a batch, each over the whole
    batch's counts, add up to the whole batch's (the agent's chunks and parts need this).
    """
    counted = steps.present & steps.supervised
    weight = _step_weights(steps)  # (B, T)
    kinds = outputs.action_type  # (B, T, 6)
    if outputs.unmasked is not None:  # each step's target type unmasked
        own = functional.one_hot(steps.action_type.clamp(min=0), len(ACTION_TYPES)).bool()
        kinds = torch.where(own, outputs.unmasked, kinds)  # (B, T, 6)
    step_loss = functional.cross_entropy(
        kinds.float().flatten(0, 1), steps.action_type.flatten(), reduction="none"
    ).reshape(counted.shape)
    for name in ARGUMENT_HEADS:
        chosen = counted & (steps.action_type == ACTION_TYPES.index(name))
        if chosen.any():
            argument = functional.cross_entropy(
                outputs.arguments[name][chosen].float(), steps.argument[chosen], reduction="none"
            )
            step_loss = step_loss.index_put(
                (chosen.nonzero(as_tuple=True)), argument, accumulate=True
            )
    terms, per_episode = {}, {}
    over = denominators or {}
    terms["bc"], per_episode["bc"] = _averages(step_loss, counted, weight, over.get("bc"))
    if outputs.characters is not None and steps.said is not None:
        targets = character_classes(steps.said)
        targets[~counted] = -100
        character_loss = functional.cross_entropy(
            outputs.characters.float().flatten(0, 2),
            targets.flatten(),
            reduction="none",
            ignore_index=-100,
        ).reshape(targets.shape)
        terms["tc"], per_episode["tc"] = _averages(
            character_loss, targets != -100, weight[..., None], over.get("tc")
        )
    total = weights["bc"] * terms["bc"]
    if "tc" in terms:
        total = total + weights["tc"] * terms["tc"]
    return Losses(total=total, terms=terms, per_episode=per_episode)


def _step_weights(steps: Steps) -> torch.Tensor:
    """[B, T]: each step's weight, 1 where the batch gives none."""
    if steps.weight is None:
        return torch.ones(steps.present.shape, device=steps.present.device)  # (B, T)
    return steps.weight.float()  # (B, T)


def _averages(
    loss: torch.Tensor,
    counted: torch.Tensor,
    weight: torch.Tensor,
    denominator: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The weighted mean Σ w·l / Σ w of `loss` over the `counted` positions, w each position's
    `weight` (broadcast to `loss`'s shape), or Σ w·l over `denominator`, for the batch; and the
    weighted mean for each episode (the first dimension). 0 where the weights sum to 0: a zero
    sum is read as 1, never clamped, since a sum of weights may be below 1."""
    zero = torch.zeros((), dtype=loss.dtype, device=loss.device)  # ()
    kept = torch.where(counted, loss, zero) * weight  # loss's shape
    weights = torch.where(counted, weight, zero)  # loss's shape
    dims = tuple(range(1, kept.dim()))
    sums = weights.sum(dims)  # (B,)
    per_episode = kept.sum(dims) / sums.masked_fill(sums == 0, 1)  # (B,)
    over = weights.sum() if denominator is None else denominator  # ()
    batch = kept.sum() / over.masked_fill(over == 0, 1)  # ()
    return batch, per_episode
