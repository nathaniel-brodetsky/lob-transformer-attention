import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class Time2Vec(nn.Module):

    def __init__(self, input_dim: int, embed_dim: int) -> None:
        super().__init__()
        self.embed_dim = embed_dim

        self.linear_freq = nn.Linear(input_dim, 1)
        self.linear_phase = nn.Parameter(torch.zeros(1))

        self.periodic_freq = nn.Linear(input_dim, embed_dim - 1)
        self.periodic_phase = nn.Parameter(torch.zeros(embed_dim - 1))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        linear_term = self.linear_freq(t) + self.linear_phase
        periodic_term = torch.sin(self.periodic_freq(t) + self.periodic_phase)

        return torch.cat([linear_term, periodic_term], dim=-1)


class RotaryPositionalEncoding(nn.Module):

    def __init__(self, d_model: int, max_seq_len: int = 4096, base: int = 10000) -> None:
        super().__init__()
        self.d_model = d_model

        inv_freq = 1.0 / (base ** (torch.arange(0, d_model, 2).float() / d_model))

        self.register_buffer("inv_freq", inv_freq)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device).float()

        freqs = torch.outer(t, self.inv_freq)

        emb = torch.cat([freqs, freqs], dim=-1)

        self.register_buffer("cos_cache", emb.cos()[None, None, :, :])
        self.register_buffer("sin_cache", emb.sin()[None, None, :, :])

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2:]
        return torch.cat([-x2, x1], dim=-1)

    def forward(self, x: torch.Tensor, seq_len: int) -> torch.Tensor:
        cos = self.cos_cache[:, :, :seq_len, :]
        sin = self.sin_cache[:, :, :seq_len, :]

        return (x * cos) + (self._rotate_half(x) * sin)
