import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """
    Sinusoidal timestep embedding.
    timesteps: (B,) float tensor in [0, 1] or similar.
    returns: (B, dim)
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=timesteps.device) / half
    )
    args = timesteps.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class FiLMBlock(nn.Module):
    """
    Token-wise MLP block with FiLM (scale/shift) conditioning from time embedding.
    """
    def __init__(self, hidden_dim: int, time_cond_dim: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

        # produces (scale, shift) each of size hidden_dim
        self.film = nn.Linear(time_cond_dim, 2 * hidden_dim)

        # Initialize FiLM to identity: scale=1, shift=0
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.film.bias.data[:hidden_dim] = 1.0  # scale bias

    def forward(self, h: torch.Tensor, t_cond: torch.Tensor) -> torch.Tensor:
        """
        h: (B, L, H)
        t_cond: (B, C)
        """
        scale_shift = self.film(t_cond)  # (B, 2H)
        scale, shift = scale_shift.chunk(2, dim=-1)  # (B, H), (B, H)
        scale = scale[:, None, :]  # (B, 1, H)
        shift = shift[:, None, :]

        # MLP + FiLM
        x = self.fc1(h)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)

        x = scale * x + shift
        x = self.act(x)
        return x


class GenMolControlHead(nn.Module):
    """
    GenMol control head that outputs a logit delta Δ of shape (B, L, V).

    Recommended use: feed last hidden states (B, L, H), not logits.

    Key properties:
    - time-conditioned via sinusoidal embedding + MLP
    - token-wise FiLM blocks
    - low-rank output projection to vocab (saves memory vs H->V directly)
    - initialized so Δ ≈ 0 at start

    Args:
        input_dim: hidden size H if using hidden states; vocab size V if using logits as input
        vocab_size: tokenizer vocab size V
        hidden_dim: internal width for control head
        time_embed_dim: size of sinusoidal time embedding
        nblocks: number of FiLM blocks
        rank: low-rank bottleneck before vocab projection
        dropout: dropout in blocks
        max_period: max_period for sinusoidal embedding
    """
    def __init__(
        self,
        input_dim: int,
        vocab_size: int,
        hidden_dim: int = 512,
        time_embed_dim: int = 64,
        nblocks: int = 4,
        rank: int = 64,
        dropout: float = 0.1,
        max_period: int = 10000,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.time_embed_dim = time_embed_dim
        self.nblocks = nblocks
        self.rank = rank
        self.max_period = max_period

        # time embedding -> conditioning vector
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # input -> hidden
        self.in_proj = nn.Linear(input_dim, hidden_dim)

        # FiLM blocks
        self.blocks = nn.ModuleList([FiLMBlock(hidden_dim, hidden_dim, dropout=dropout) for _ in range(nblocks)])

        # low-rank output: hidden -> rank -> vocab
        self.to_rank = nn.Linear(hidden_dim, rank)
        self.to_vocab = nn.Linear(rank, vocab_size)

        # Initialize final projection to produce ~0 deltas at start
        nn.init.zeros_(self.to_vocab.weight)
        nn.init.zeros_(self.to_vocab.bias)

    def forward(self, x_in: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        x_in: (B, L, input_dim)  [hidden states preferred]
        t:    (B,) float
        returns Δ: (B, L, V)
        """
        t_emb = timestep_embedding(t, self.time_embed_dim, max_period=self.max_period)  # (B, Te)
        t_cond = self.time_mlp(t_emb)  # (B, Hc)

        h = self.in_proj(x_in)  # (B, L, hidden_dim)
        h = F.silu(h)

        for blk in self.blocks:
            h = h + blk(h, t_cond)  # residual

        r = self.to_rank(h)  # (B, L, rank)
        r = F.silu(r)
        delta = self.to_vocab(r)  # (B, L, V)
        return delta
