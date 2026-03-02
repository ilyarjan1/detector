from __future__ import annotations

import torch
import torch.nn as nn

from src.models.frequency_branch import FrequencyResidualBranch
from src.models.reconstruction_branch import ReconstructionBranch


class HybridDetector(nn.Module):
    def __init__(self, branch_dim: int = 128, hidden_dim: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.freq_branch = FrequencyResidualBranch(out_dim=branch_dim)
        self.recon_branch = ReconstructionBranch(out_dim=branch_dim)

        self.classifier = nn.Sequential(
            nn.Linear(branch_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        zf = self.freq_branch(x)
        zr = self.recon_branch(x)
        z = torch.cat([zf, zr], dim=1)
        return self.classifier(z).squeeze(1)
