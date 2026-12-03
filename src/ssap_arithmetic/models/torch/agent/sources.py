"""Source tags: one learned vector per source, added to every token as it enters a buffer, so
working memory reads where a token came from, never what it means.

The agent tags with five of the table's ten rows: view, own_speech, heard, stm and null. The other
five are never read. The table keeps all ten: removing them would change the order and number of
the parameters drawn from a seed, and so the initialisation of every trained run.
"""

from collections.abc import Sequence

import torch
from torch import nn

__all__ = ["SOURCES", "Sources"]

SOURCES = (
    "view",  # the grid as perceived
    "imagined_view",  # never read
    "teacher_speech",  # never read
    "own_speech",  # the step's own utterance, as the action module reads it
    "own_thought",  # never read
    "heard",  # heard text, whoever said it
    "stm",  # the short-term memory read
    "ltm",  # never read
    "reward",  # never read
    "null",  # "nothing here is worth reading"
)


class Sources(nn.Module):
    """The sources' table: one d-vector per source, in SOURCES' order."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.table = nn.Embedding(len(SOURCES), d_model)

    def tag(self, x: torch.Tensor, sources: str | Sequence[str]) -> torch.Tensor:
        """`x` [B, N, d] with each row's source vector added to every token: one source for every
        row, or one per row."""
        if isinstance(sources, str):  # made on the device: no copy from the host, so no wait
            index = torch.full((x.shape[0],), SOURCES.index(sources), device=x.device)  # (B,)
        else:
            index = torch.tensor([SOURCES.index(name) for name in sources], device=x.device)
        tagged: torch.Tensor = x + self.table(index)[:, None, :]  # (B, N, d)
        return tagged
