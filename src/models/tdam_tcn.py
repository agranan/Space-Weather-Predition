from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.tdam import TwoDimensionalAttention


class CausalDilatedBlock(nn.Module):
    """Residual 1D causal dilated convolution block (kernel_size=2)."""

    def __init__(self, channels: int, dilation: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.pad = dilation  # (kernel_size - 1) * dilation for kernel_size=2
        self.conv = nn.Conv1d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=2,
            dilation=dilation,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        out = F.pad(x, (self.pad, 0))
        out = self.dropout(F.relu(self.conv(out)))
        return x + out


class TDAM_TCN(nn.Module):
    """
    TDAM with Dilated Causal 1D ConvNet (TCN) backbone + Autoregressive (AR)
    linear bypass on bulk solar wind speed.
    """

    def __init__(
        self,
        input_features: int = 7,
        latent_channels: int = 3,
        tcn_channels: int = 32,
        seq_len: int = 96,
        ar_window: int = 96,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.ar_window = min(ar_window, seq_len)

        self.attention = TwoDimensionalAttention(
            seq_len=seq_len,
            input_features=input_features,
        )
        self.feature_proj = nn.Sequential(
            nn.Linear(input_features, latent_channels),
            nn.ReLU(),
        )
        self.in_conv = nn.Conv1d(latent_channels, tcn_channels, kernel_size=1)

        # Dilations [1, 2, 4, 8, 16, 32, 64] give a 128-hour causal receptive field (> 96h)
        dilations = [1, 2, 4, 8, 16, 32, 64]
        self.tcn_blocks = nn.ModuleList(
            [
                CausalDilatedBlock(
                    channels=tcn_channels,
                    dilation=d,
                    dropout=dropout,
                )
                for d in dilations
            ]
        )

        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(tcn_channels, 1)

        # Autoregressive linear shortcut over recent bulk wind speed (feature index 0)
        self.ar_linear = nn.Linear(self.ar_window, 1)

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # x: (B, T, F)
        attended, time_weights, feat_weights = self.attention(x)
        latent = self.feature_proj(attended)  # (B, T, latent_channels)

        h = self.in_conv(latent.transpose(1, 2))  # (B, tcn_channels, T)
        for block in self.tcn_blocks:
            h = block(h)

        h_last = h[:, :, -1]  # final causal state at issue time t: (B, tcn_channels)
        deep_out = self.head(self.dropout(h_last)).squeeze(-1)  # (B,)

        # AR bypass on standardized solar wind speed channel
        speed_hist = x[:, -self.ar_window :, 0]  # (B, ar_window)
        ar_out = self.ar_linear(speed_hist).squeeze(-1)  # (B,)

        out = deep_out + ar_out

        if return_attention:
            return out, {
                "time_weights": time_weights,
                "feature_weights": feat_weights,
            }
        return out