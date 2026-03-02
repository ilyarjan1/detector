from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrozenReconstructor(nn.Module):
    """Placeholder reconstructor. Replace with diffusers pipeline in later phase."""

    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Cheap proxy reconstruction for initial experiments.
        return F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)


class ReconstructionBranch(nn.Module):
    def __init__(self, out_dim: int = 128) -> None:
        super().__init__()
        self.reconstructor = FrozenReconstructor()
        for p in self.reconstructor.parameters():
            p.requires_grad = False

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(128, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            x_hat = self.reconstructor(x)
        residual = x - x_hat
        z = self.encoder(residual).flatten(1)
        return self.proj(z)
