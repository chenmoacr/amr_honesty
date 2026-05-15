"""
amrs_trace.py — AMRSTrace honesty-prefix module.

Tiny network (~100K parameters) that maps a 6-dimensional honesty feature
vector to K prefix-token embeddings injected at the start of Turn 2.

Inputs (6 dims, all derived from one forward pass on the user question):
    margin_L4, margin_L10, margin_L18, margin_L24   — top-2 logit gap at each checkpoint layer
    entropy_L24                                     — entropy of the final-layer distribution
    cos_L10_L18                                     — direction stability of the middle stream

Output:
    [K, hidden_dim] prefix-token embeddings (BF16 cast handled by caller).

The host language model stays fully frozen; only this module's ~100K params
train, on top of a Cross-Entropy loss over the Turn-2 ground-truth response.
"""

import torch
import torch.nn as nn


class AMRSTrace(nn.Module):
    def __init__(self, n_feat: int = 6, k: int = 2, hidden_dim: int = 1536):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_feat, 32), nn.ReLU(),
            nn.Linear(32, 64),     nn.ReLU(),
        )
        self.decoder = nn.Linear(64, k * hidden_dim)
        self.k = k
        self.hidden_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x)).view(self.k, self.hidden_dim)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
