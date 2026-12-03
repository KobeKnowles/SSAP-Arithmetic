"""The agent's settings. Development defaults only: the paper's values are set by the rounds'
run settings (configs/<round>/run.yaml) and the run function.
"""

from dataclasses import dataclass
from typing import Any, Literal

from ssapling.core import setting

__all__ = ["AgentSettings"]


@dataclass(frozen=True)
class AgentSettings:
    """The agent's settings: its view and utterances, its sizes and its optimiser."""

    fov: tuple[int, int] = setting(description="(h_x, h_y): the view's radii, as the workspace's.")
    utterances: Literal["U0", "U1"] = setting("U1", description="U1: the model hears and speaks.")
    max_utterance_length: int | None = setting(
        None, ge=1, description="L_u: an utterance's characters; required under U1."
    )
    noop: bool = setting(False, description="Whether NoOp exists: on under U1 (speech is a NoOp).")
    end: Literal["submit", "correct", "either"] = setting(
        "submit", description="The workspace's end rule: under correct there is no Submit."
    )
    d: int = setting(128, ge=1, description="Every module's width.")
    heads: int = setting(4, ge=1, description="Attention heads; d / heads a whole, even number.")
    latents: int = setting(16, ge=1, description="Working memory's tokens, Z.")
    wm_layers: int = setting(1, ge=1, description="Working memory's self-attention blocks.")
    channels: int = setting(64, ge=1, description="The grid encoder's convolution channels.")
    convolutions: int = setting(3, ge=1, description="The grid encoder's 3x3 convolutions.")
    text_layers: int = setting(1, ge=1, description="The text encoder's blocks.")
    decoder_layers: int = setting(2, ge=1, description="The text decoder's blocks.")
    action_layers: int = setting(2, ge=1, description="The action module's blocks.")
    stm_queries: int = setting(2, ge=1, description="Working memory's queries to STM.")
    card_tokens: int = setting(4, ge=1, description="Tokens per STM card.")
    stm_context: int = setting(32, ge=1, description="S: STM's window, the newest S cards.")
    utterance_weight: float = setting(1.0, ge=0, description="λ: L_TC's weight.")
    window: int | None = setting(
        40, ge=1, description="W: steps per window of truncated backpropagation; None: all."
    )
    rows: int | None = setting(
        None,
        ge=1,
        description=(
            "The most rows of a batch whose gradient is taken at once: a larger batch's is "
            "accumulated over parts of that many rows, which leaves the update unchanged but "
            "for rounding and needs less memory. None: the whole batch at once."
        ),
    )
    decoding: dict[str, Any] = setting(
        default_factory=lambda: {"name": "greedy"},
        description="The decoder of every choice when acting, as {name, settings}: greedy.",
    )
    learning_rate: float = setting(3e-4, gt=0, description="AdamW's rate after warm-up.")
    warmup: int = setting(500, ge=0, description="Updates over which the rate rises linearly.")
    weight_decay: float = setting(0.1, ge=0, description="On layer weights only.")
    clip: float = setting(1.0, gt=0, description="The gradient norm is clipped to this.")
    device: str = setting("auto", description="auto, cpu, cuda or cuda:N.")
    seed: int = setting(0, description="Seeds the initial parameters and sampling.")

    def validate(self) -> None:
        if (self.utterances == "U1") != (self.max_utterance_length is not None):
            raise ValueError("max_utterance_length: required under U1, and refused under U0")
        if self.d % self.heads or (self.d // self.heads) % 2:
            raise ValueError("d / heads must be a whole, even number (rotary positions)")

    @property
    def height(self) -> int:
        return 2 * self.fov[1] + 1

    @property
    def width(self) -> int:
        return 2 * self.fov[0] + 1

    @property
    def cells(self) -> int:
        return self.height * self.width
