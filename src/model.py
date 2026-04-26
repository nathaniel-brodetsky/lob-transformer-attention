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


class MultiHeadAttention(nn.Module):

    def __init__(
            self,
            d_model: int,
            num_heads: int,
            dropout: float = 0.1,
            use_rotary: bool = True,
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.scale = math.sqrt(self.d_k)
        self.use_rotary = use_rotary

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)

        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        if use_rotary:
            self.rope = RotaryPositionalEncoding(self.d_k)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in [self.W_q, self.W_k, self.W_v, self.W_o]:
            nn.init.xavier_uniform_(module.weight)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        return x.view(B, T, self.num_heads, self.d_k).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, H, T, D = x.shape
        return x.transpose(1, 2).contiguous().view(B, T, H * D)

    def forward(
            self,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        B, T_q, _ = query.shape
        _, T_k, _ = key.shape

        Q = self._split_heads(self.W_q(query))
        K = self._split_heads(self.W_k(key))
        V = self._split_heads(self.W_v(value))

        if self.use_rotary:
            Q = self.rope(Q, T_q)
            K = self.rope(K, T_k)

        attn_logits = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        if mask is not None:
            attn_logits = attn_logits.masked_fill(mask == 0, float("-inf"))

        attn_weights = F.softmax(attn_logits, dim=-1)
        attn_weights_dropped = self.attn_dropout(attn_weights)

        context = torch.matmul(attn_weights_dropped, V)
        output = self.resid_dropout(self.W_o(self._merge_heads(context)))

        return output, attn_weights


class FeedForward(nn.Module):

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.net.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerEncoderLayer(nn.Module):

    def __init__(
            self,
            d_model: int,
            num_heads: int,
            d_ff: int,
            dropout: float = 0.1,
            use_rotary: bool = True,
            pre_norm: bool = True,
    ) -> None:
        super().__init__()
        self.pre_norm = pre_norm
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout, use_rotary)
        self.ff = FeedForward(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-6)

    def forward(
            self,
            x: torch.Tensor,
            mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        if self.pre_norm:
            normed = self.norm1(x)
            attn_out, attn_weights = self.self_attn(normed, normed, normed, mask)
            x = x + attn_out

            x = x + self.ff(self.norm2(x))
        else:
            attn_out, attn_weights = self.self_attn(x, x, x, mask)
            x = self.norm1(x + attn_out)
            x = self.norm2(x + self.ff(x))

        return x, attn_weights


class LOBInputProjection(nn.Module):

    def __init__(
            self,
            lob_depth: int,
            num_features_per_level: int,
            d_model: int,
            time_embed_dim: int,
            dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.lob_depth = lob_depth
        self.num_features_per_level = num_features_per_level
        raw_dim = lob_depth * num_features_per_level

        self.time2vec = Time2Vec(1, time_embed_dim)

        self.lob_proj = nn.Sequential(
            nn.Linear(raw_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.time_proj = nn.Linear(time_embed_dim, d_model)

        self.fusion = nn.Linear(d_model * 2, d_model)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
            self, lob_snapshot: torch.Tensor, timestamps: torch.Tensor
    ) -> torch.Tensor:
        B, T, _ = lob_snapshot.shape[:3]

        lob_flat = lob_snapshot.view(B, T, -1)
        lob_emb = self.lob_proj(lob_flat)

        ts = timestamps.unsqueeze(-1).float()
        time_emb = self.time2vec(ts)
        time_emb = self.time_proj(time_emb)

        fused = torch.cat([lob_emb, time_emb], dim=-1)
        return self.fusion(fused)


class RegimeHead(nn.Module):

    def __init__(self, d_model: int, num_regimes: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, num_regimes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.classifier.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = x[:, 0, :]
        return self.classifier(pooled)


class LOBTransformer(nn.Module):

    def __init__(
            self,
            lob_depth: int = 10,
            num_features_per_level: int = 4,
            d_model: int = 256,
            num_heads: int = 8,
            num_layers: int = 6,
            d_ff: int = 1024,
            time_embed_dim: int = 64,
            num_regimes: int = 4,
            max_seq_len: int = 512,
            dropout: float = 0.1,
            use_rotary: bool = True,
            pre_norm: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        self.input_projection = LOBInputProjection(
            lob_depth=lob_depth,
            num_features_per_level=num_features_per_level,
            d_model=d_model,
            time_embed_dim=time_embed_dim,
            dropout=dropout,
        )

        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                dropout=dropout,
                use_rotary=use_rotary,
                pre_norm=pre_norm,
            )
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.regime_head = RegimeHead(d_model, num_regimes, dropout)

    def forward(
            self,
            lob_snapshot: torch.Tensor,
            timestamps: torch.Tensor,
            mask: Optional[torch.Tensor] = None,
            return_all_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[list]]:

        B = lob_snapshot.shape[0]

        x = self.input_projection(lob_snapshot, timestamps)

        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)

        all_attn_weights: list = []
        last_attn_weights: Optional[torch.Tensor] = None

        for layer in self.encoder_layers:
            x, attn_weights = layer(x, mask)
            if return_all_attn:
                all_attn_weights.append(attn_weights.detach())
            last_attn_weights = attn_weights

        x = self.final_norm(x)
        logits = self.regime_head(x)

        return (
            logits,
            last_attn_weights,
            all_attn_weights if return_all_attn else None,
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
