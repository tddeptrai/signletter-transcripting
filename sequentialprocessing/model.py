from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from vocab import NUM_CLASSES


def causal_window_mask(length: int, window: int, device: torch.device) -> torch.Tensor:
    """Boolean attention mask: True blocks future and too-old frames."""
    positions = torch.arange(length, device=device)
    distance = positions[:, None] - positions[None, :]
    return (distance < 0) | (distance > window)


class FeedForward(nn.Module):
    def __init__(self, width: int, multiplier: int = 2, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * multiplier),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width * multiplier, width),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CausalConvModule(nn.Module):
    """Conformer convolution with left-only temporal padding."""

    def __init__(self, width: int, kernel: int = 7, dropout: float = 0.1):
        super().__init__()
        self.kernel = kernel
        self.norm = nn.LayerNorm(width)
        self.pointwise_in = nn.Linear(width, 2 * width)
        self.depthwise = nn.Conv1d(width, width, kernel, groups=width)
        self.mid_norm = nn.LayerNorm(width)
        self.pointwise_out = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.glu(self.pointwise_in(self.norm(x)), dim=-1)
        y = y.transpose(1, 2)
        y = F.pad(y, (self.kernel - 1, 0))
        y = self.depthwise(y).transpose(1, 2)
        y = self.pointwise_out(F.silu(self.mid_norm(y)))
        return self.dropout(y)


class ConformerBlock(nn.Module):
    def __init__(
        self,
        width: int,
        heads: int,
        kernel: int,
        ff_multiplier: int,
        dropout: float,
    ):
        super().__init__()
        self.ff1 = FeedForward(width, ff_multiplier, dropout)
        self.attn_norm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(
            width, heads, dropout=dropout, batch_first=True
        )
        self.attn_dropout = nn.Dropout(dropout)
        self.conv = CausalConvModule(width, kernel, dropout)
        self.ff2 = FeedForward(width, ff_multiplier, dropout)
        self.out_norm = nn.LayerNorm(width)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ff1(x)
        h = self.attn_norm(x)
        h, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + self.attn_dropout(h)
        x = x + self.conv(x)
        x = x + 0.5 * self.ff2(x)
        return self.out_norm(x)


class FingerspellingModel(nn.Module):
    """Causal Conformer that produces CTC logits for complete-clip decoding."""

    def __init__(
        self,
        in_dim: int = 100,
        width: int = 160,
        blocks: int = 4,
        heads: int = 4,
        kernel: int = 7,
        window: int = 60,
        ff_multiplier: int = 2,
        dropout: float = 0.1,
        num_classes: int = NUM_CLASSES,
    ):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        if window < 0:
            raise ValueError("window must be non-negative")
        self.window = window
        self.input = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, width), nn.Dropout(dropout)
        )
        self.pre_conv = CausalConvModule(width, kernel, dropout)
        self.blocks = nn.ModuleList(
            ConformerBlock(width, heads, kernel, ff_multiplier, dropout)
            for _ in range(blocks)
        )
        self.ctc_head = nn.Linear(width, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected input shape (B,T,F), got {tuple(x.shape)}")
        mask = causal_window_mask(x.shape[1], self.window, x.device)
        h = self.input(x)
        h = h + self.pre_conv(h)
        for block in self.blocks:
            h = block(h, mask)
        return self.ctc_head(h)


class GRUBaseline(nn.Module):
    """Unidirectional recurrent baseline with the same CTC output contract."""

    def __init__(
        self,
        in_dim: int = 100,
        hidden: int = 192,
        layers: int = 2,
        dropout: float = 0.1,
        num_classes: int = NUM_CLASSES,
    ):
        super().__init__()
        self.input = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden))
        self.gru = nn.GRU(
            hidden,
            hidden,
            layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.ctc_head = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected input shape (B,T,F), got {tuple(x.shape)}")
        h, _ = self.gru(self.input(x))
        return self.ctc_head(h)


