"""The optimiser recipe and initialisation: AdamW with weight decay on the weights of linear,
convolution and embedding layers only (never learned vectors such as Z0, the null token, the
source vectors or pooling queries, nor norms or biases), a linear warm-up, and gradient-norm
clipping.

The source vectors are kept in an embedding table (`Sources`), but are learned vectors, one per
source, so they are not decayed. Every weight starts normal(0, 0.02), every bias zero;
convolutions are initialised after the other layers. Then each Pool's value and output layers
are redrawn at std 1/sqrt(d). The order of these draws from a seed fixes every run's initial
parameters.
"""

import torch
from torch import nn

from ..blocks import Pool
from .sources import Sources

__all__ = ["Optimiser", "decayed", "initialise"]

_LAYERS = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Embedding)


def decayed(module: nn.Module) -> set[int]:
    """The ids of the parameters weight decay applies to: layers' weights, but not the source
    vectors' table."""
    layers = {id(layer.weight) for layer in module.modules() if isinstance(layer, _LAYERS)}
    sources = {id(part.table.weight) for part in module.modules() if isinstance(part, Sources)}
    return layers - sources


def initialise(module: nn.Module) -> None:
    """Linear, embedding and then convolution weights normal(0, 0.02); their biases zero; then
    each Pool's value and output layers at std 1/sqrt(d)."""
    for layer in module.modules():
        if isinstance(layer, nn.Linear | nn.Embedding):
            nn.init.normal_(layer.weight, std=0.02)
        if isinstance(layer, nn.Linear) and layer.bias is not None:
            nn.init.zeros_(layer.bias)
    for layer in module.modules():  # after the others, in the order of the draws from a seed
        if isinstance(layer, nn.Conv1d | nn.Conv2d):
            nn.init.normal_(layer.weight, std=0.02)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
    for pool in module.modules():  # last, in the order of the draws from a seed
        if isinstance(pool, Pool):
            d = pool.queries.shape[-1]
            for linear in (pool.attention.value, pool.attention.output):
                nn.init.normal_(linear.weight, std=d**-0.5)


class Optimiser:
    """AdamW over `owner`'s parameters, decaying its layer weights, with a linear warm-up and
    clipping."""

    def __init__(
        self,
        owner: nn.Module,
        *,
        learning_rate: float,
        warmup: int,
        weight_decay: float,
        clip: float,
    ) -> None:
        chosen = list(owner.parameters())
        decay = decayed(owner)
        self.parameters = chosen
        self.clip = clip
        self.optimiser = torch.optim.AdamW(
            [
                {"params": [p for p in chosen if id(p) in decay], "weight_decay": weight_decay},
                {"params": [p for p in chosen if id(p) not in decay], "weight_decay": 0.0},
            ],
            lr=learning_rate,
        )
        self.schedule = torch.optim.lr_scheduler.LambdaLR(
            self.optimiser, lambda update: min(1.0, (update + 1) / (warmup + 1))
        )

    @property
    def rate(self) -> float:
        """The learning rate the next step uses."""
        return float(self.schedule.get_last_lr()[0])

    def zero(self) -> None:
        self.optimiser.zero_grad(set_to_none=True)

    def step(self) -> float:
        """Clip the gradients' norm, take a step and advance the warm-up; return the norm before
        clipping."""
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.clip)
        self.optimiser.step()
        self.schedule.step()
        return float(norm)

    def state_dict(self) -> dict[str, object]:
        return {"optimiser": self.optimiser.state_dict(), "schedule": self.schedule.state_dict()}

    def load_state_dict(self, state: dict[str, object]) -> None:
        self.optimiser.load_state_dict(state["optimiser"])  # type: ignore[arg-type]
        self.schedule.load_state_dict(state["schedule"])  # type: ignore[arg-type]
