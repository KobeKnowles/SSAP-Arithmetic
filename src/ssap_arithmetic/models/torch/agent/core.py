"""The agent's modules: the character table, the grid and text encoders, the sources, STM's
cards and reader, working memory, under U1 the text decoder, and the action module.

**One table**, 256 x d, embeds grid cells, heard text and the text decoder's inputs, so a 7 on the
page and a 7 in speech start as one vector. Output heads are separate layers, never tied to it.
Rows 130, 131 and 134 to 255 are never read. The table keeps all 256: removing them would change
the order and number of the parameters drawn from a seed, and so the initialisation of every
trained run.

**The grid encoder** reads each cell's embedding multiplied by 1/0.02 = 50, at every step: the
embeddings start at std 0.02 (`optimiser.initialise`), so the encoder reads them at unit scale.

**The text encoder** is E of each character, then `text_layers` blocks with rotary positions; PAD
is masked, and every position also attends to position 0, so an empty utterance gives finite
values, wholly masked. **The text decoder** is `decoder_layers` decoder blocks reading Z, its
inputs E of a start token and of the characters before, 129 classes out (ASCII, then EOS).

**The action module**: each visible cell attends to a conditioning set ([Z ; U], `network.py`),
then `action_layers` blocks; the cells' mean gives the type, the direction and the symbol, and the
arm is a pointer, the mean's query scored against each cell's key. A type the settings make
impossible is at -inf: NoOp with `noop` off, Submit under `end: correct`.
"""

import math

import torch
from torch import nn

from ssap_arithmetic.environments import PAD

from ...vocabulary import ACTION_TYPES, SIZE
from ..blocks import Attention, Block, DecoderBlock, RMSNorm
from ..encoder import Encoder
from .memory import Cards, STMReader, WorkingMemory
from .registry import registry
from .settings import AgentSettings
from .sources import Sources

__all__ = ["NOOP", "SUBMIT", "ActionModule", "Core"]

NOOP, SUBMIT = ACTION_TYPES.index("noop"), ACTION_TYPES.index("submit")


class ActionModule(nn.Module):
    """Cells attending to a conditioning set, then blocks, then the type and argument heads."""

    def __init__(self, d_model: int, heads: int, layers: int) -> None:
        super().__init__()
        self.cell_norm = RMSNorm(d_model)
        self.condition_norm = RMSNorm(d_model)
        self.cross = Attention(d_model, heads)
        self.layers = nn.ModuleList(Block(d_model, heads) for _ in range(layers))
        self.norm = RMSNorm(d_model)
        self.action_type = nn.Linear(d_model, len(ACTION_TYPES))
        self.move_body = nn.Linear(d_model, 8)
        self.write = nn.Linear(d_model, 128)
        self.arm_query = nn.Linear(d_model, d_model, bias=False)
        self.arm_key = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self, cells: torch.Tensor, condition: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """The type's scores [B, 6] and each argument head's (move_body [B, 8], move_arm [B, C],
        write [B, 128]), from the view's cells [B, C, d] attending to `condition` [B, M, d] where
        `mask` [B, M]."""
        attended = self.cross(self.cell_norm(cells), self.condition_norm(condition), mask)
        h = cells + attended  # (B, C, d)
        for layer in self.layers:
            h = layer(h)  # (B, C, d): each cell's position is in its token
        h = self.norm(h)  # (B, C, d)
        pooled = h.mean(1)  # (B, d)
        query = self.arm_query(pooled)[:, None, :]  # (B, 1, d)
        arm = (query * self.arm_key(h)).sum(-1) / math.sqrt(h.shape[-1])  # (B, C)
        arguments = {
            "move_body": self.move_body(pooled),  # (B, 8)
            "move_arm": arm,
            "write": self.write(pooled),  # (B, 128)
        }
        kinds: torch.Tensor = self.action_type(pooled)  # (B, 6)
        return kinds, arguments


class Core(nn.Module):
    """The agent's modules but the action module, which the network adds before it initialises
    the whole (`network.AgentNetwork`)."""

    def __init__(self, settings: AgentSettings) -> None:
        super().__init__()
        d, heads = settings.d, settings.heads
        self.settings = settings
        self.registry = registry(settings)
        self.table = nn.Embedding(SIZE, d)
        self.encoder = Encoder(d, settings.channels, settings.convolutions)
        self.grid_scale = 1 / 0.02  # the cells' embeddings at unit scale: x 50
        self.text_layers = nn.ModuleList(Block(d, heads) for _ in range(settings.text_layers))
        self.sources = Sources(d)
        self.cards = Cards(d, heads, settings.card_tokens)
        self.reader = STMReader(d, settings.stm_queries)
        self.memory = WorkingMemory(settings, self.registry)
        if settings.utterances == "U1":
            layers = settings.decoder_layers
            self.decoder = nn.ModuleList(DecoderBlock(d, heads) for _ in range(layers))
            self.decoder_norm = RMSNorm(d)
            self.characters = nn.Linear(d, 129)

    def grid(
        self, embedded: torch.Tensor, arm: torch.Tensor, x: torch.Tensor, y: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The grid encoder on embedded cells [B, H, W, d], at unit scale (x 50)."""
        found: tuple[torch.Tensor, torch.Tensor] = self.encoder(
            embedded * self.grid_scale, arm, x, y
        )
        return found

    def encode_text(self, text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Text [B, L] (its characters, then PAD) through the text encoder: its tokens [B, L, d]
        and which are real [B, L]."""
        b, length = text.shape
        real = text != PAD  # (B, L)
        keys = real.clone()  # (B, L)
        keys[:, 0] = True
        positions = torch.arange(length, device=text.device).expand(b, -1)  # (B, L)
        mask = keys[:, None, :].expand(b, length, length)  # (B, L, L)
        x = self.table(text)  # (B, L, d)
        for layer in self.text_layers:
            x = layer(x, positions, mask)  # (B, L, d)
        return x, real

    def decode(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """The decoder's scores [B, n, 129] at each of its inputs `x` [B, n, d], reading `z`."""
        for layer in self.decoder:
            x = layer(x, z)  # (B, n, d)
        scores: torch.Tensor = self.characters(self.decoder_norm(x))  # (B, n, 129)
        return scores

    def impossible(self) -> torch.Tensor:
        """[6] bool: the action types the settings rule out."""
        ruled = torch.zeros(len(ACTION_TYPES), dtype=torch.bool, device=self.table.weight.device)
        ruled[NOOP] = not self.settings.noop
        ruled[SUBMIT] = self.settings.end == "correct"
        return ruled  # (6,)
