# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn


class GuidanceHead(nn.Module):
    """IIFT guidance head that predicts a vocabulary-sized logit delta.

    The head conditions on token-wise features (hidden states or logits) and
    normalized time t in [0, 1].
    """

    def __init__(
        self,
        input_dim: int,
        vocab_size: int,
        hidden_dim: int = 512,
        time_embed_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.SiLU(),
        )
        self.delta_mlp = nn.Sequential(
            nn.Linear(input_dim + time_embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, vocab_size),
        )

        # Start from "no guidance" to avoid destabilizing the base model.
        nn.init.zeros_(self.delta_mlp[-1].weight)
        nn.init.zeros_(self.delta_mlp[-1].bias)

    def forward(self, token_features: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        time_emb = self.time_mlp(t.unsqueeze(1))
        time_emb = time_emb.expand(-1, token_features.size(1), -1)
        head_in = torch.cat([token_features, time_emb], dim=-1)
        return self.delta_mlp(head_in)
