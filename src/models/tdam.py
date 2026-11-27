from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoDimensionalAttention(nn.Module):
    """Two-dimensional attention module for TDAM-GRU."""
    def __init__(self, seq_len: int = 96, input_features: int = 7) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.input_features = input_features

        # Temporal attention along axis T=96 (after permuting to B, F, T)
        self.time_fc1 = nn.Linear(seq_len, seq_len)
        self.time_fc2 = nn.Linear(seq_len, seq_len)

        # Feature attention along axis F=7 (on B, T, F)
        self.feat_fc1 = nn.Linear(input_features, input_features)
        self.feat_fc2 = nn.Linear(input_features, input_features)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: (B, T, F)
        x_perm = x.permute(0, 2, 1)  # (B, F, T)
        time_scores = self.time_fc2(torch.tanh(self.time_fc1(x_perm)))  # (B, F, T)
        time_weights = F.softmax(time_scores, dim=-1).permute(0, 2, 1)  # (B, T, F)

        feat_scores = self.feat_fc2(torch.tanh(self.feat_fc1(x)))  # (B, T, F)
        feat_weights = F.softmax(feat_scores, dim=-1)  # (B, T, F)

        # Joint 2D attention modulation (scaled by T to preserve GRU input magnitude)
        attn_2d = time_weights * feat_weights  # (B, T, F)
        attended = x * attn_2d * self.seq_len

        return attended, time_weights.mean(dim=-1), feat_weights


class TDAM(nn.Module):
    """TDAM-GRU model for solar wind speed prediction."""
    def __init__(
        self,
        input_features: int = 7,
        latent_channels: int = 3,
        gru_hidden_size: int = 32,
        seq_len: int = 96,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.attention = TwoDimensionalAttention(
            seq_len=seq_len,
            input_features=input_features,
        )
        self.feature_proj = nn.Sequential(
            nn.Linear(input_features, latent_channels),
            nn.ReLU(),
        )
        self.gru = nn.GRU(
            input_size=latent_channels,
            hidden_size=gru_hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(gru_hidden_size, 1)

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        attended, time_weights, feat_weights = self.attention(x)
        latent = self.feature_proj(attended)  # (B, T, 3)
        _, h_n = self.gru(latent)  # (1, B, 32)
        out = self.head(self.dropout(h_n.squeeze(0))).squeeze(-1)  # (B,)

        if return_attention:
            return out, {
                "time_weights": time_weights,
                "feature_weights": feat_weights,
            }
        return out