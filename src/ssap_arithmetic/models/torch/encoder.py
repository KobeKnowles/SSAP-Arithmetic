"""The grid encoder, used by the agent.

Each visible cell's symbol, embedded by the shared character table, is concatenated channel-wise
with the arm's one-hot channel and the cell's x and y offsets from the body; 3x3 convolutions with
same padding and no pooling give one feature vector per cell (the features, which the agent
doesn't read), and a linear map takes each to d_model: one token per cell, in row-major order.
"""

import torch
from torch import nn

__all__ = ["Encoder"]


class Encoder(nn.Module):
    def __init__(self, d_model: int, channels: int, convolutions: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        inputs = d_model + 3  # the cell's embedding, the arm, x and y
        for _ in range(convolutions):
            layers += [nn.Conv2d(inputs, channels, kernel_size=3, padding=1), nn.GELU()]
            inputs = channels
        self.convolutions = nn.Sequential(*layers)
        self.project = nn.Linear(channels, d_model, bias=False)

    def forward(
        self, embedded: torch.Tensor, arm: torch.Tensor, x: torch.Tensor, y: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The features [N, H*W, channels] and tokens [N, H*W, d_model] of N views: `embedded`
        [N, H, W, d_model], `arm` [N, H, W], and the offsets `x` and `y` [H, W]."""
        n, height, width = arm.shape
        grid = torch.cat(
            [
                embedded.permute(0, 3, 1, 2),
                arm[:, None].to(embedded.dtype),
                x.to(embedded.dtype).expand(n, 1, height, width),
                y.to(embedded.dtype).expand(n, 1, height, width),
            ],
            dim=1,
        )
        features = self.convolutions(grid).flatten(2).transpose(1, 2)
        return features, self.project(features)
