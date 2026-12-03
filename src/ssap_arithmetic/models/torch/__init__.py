"""PyTorch helpers: the step layout, collation, losses as named terms, devices and precision,
decoders and lane batching, and the agent (`agent/`). One of the two places in src/
that may import PyTorch, and only with a PyTorch extra installed: its modules import it, so this
package itself imports anywhere.
"""

__all__ = ["register_components"]


def register_components() -> None:
    """Register this package's components in SSAPling's registries: the collator `steps`, the
    model `agent`, and the codec `torch`, which lets a run's store checkpoint a
    PyTorch model. Safe to call more than once; a worker process calls it as its setup."""
    from ssapling.data import codecs, collators
    from ssapling.models import registry

    from .agent.model import AgentModel
    from .codec import TorchCodec
    from .collation import StepsCollator

    collators.register("steps", StepsCollator)
    registry.register("agent", AgentModel)
    codecs.register("torch", TorchCodec)
