from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.url_features import CHAR_VOCAB_SIZE, PAD_IDX
from src.models.attention import AdditiveAttentionPooling, MaskedMeanPooling


class URLBranch(nn.Module):
    """
    Character-Level Multi-Scale CNN + BiLSTM + Attention Pooling (Section III-B).
    Produces u ∈ R^256.
    """

    def __init__(
        self,
        vocab_size: int = CHAR_VOCAB_SIZE,
        embed_dim: int = 128,
        kernels: tuple[int, ...] = (3, 5, 7),
        cnn_channels: int = 128,
        lstm_hidden: int = 128,
        lstm_layers: int = 2,
        dropout: float = 0.2,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.embed_drop = nn.Dropout(dropout)

        self.convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(embed_dim, cnn_channels, kernel_size=k, padding=k // 2),
                    nn.BatchNorm1d(cnn_channels),
                    nn.GELU(),
                )
                for k in kernels
            ]
        )
        conv_out_dim = cnn_channels * len(kernels)
        self.conv_pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv_drop = nn.Dropout(dropout)

        self.bilstm = nn.LSTM(
            input_size=conv_out_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.out_dim = lstm_hidden * 2  # 256
        self.pool = (
            AdditiveAttentionPooling(self.out_dim)
            if use_attention
            else MaskedMeanPooling()
        )
        self.out_norm = nn.LayerNorm(self.out_dim)

    def forward(self, url_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Args:
            url_ids: (B, L_url)
        Returns:
            u: (B, 256)
            attn_weights: (B, L_url//2) or None
        """
        mask = (url_ids != PAD_IDX).long()
        lengths = mask.sum(dim=1)
        max_len = max(8, int(lengths.max().item()))
        if max_len % 2 != 0:
            max_len += 1
        max_len = min(max_len, url_ids.size(1))
        url_ids = url_ids[:, :max_len]
        mask = mask[:, :max_len]

        x = self.embed_drop(self.embedding(url_ids))  # (B, L, E)
        x_conv_in = x.transpose(1, 2)  # (B, E, L)
        conv_feats = [conv(x_conv_in) for conv in self.convs]
        x_cat = self.conv_pool(torch.cat(conv_feats, dim=1)).transpose(1, 2)  # (B, L//2, 3*C)
        x_cat = self.conv_drop(x_cat)

        seq_out, _ = self.bilstm(x_cat)  # (B, L//2, 256)
        pooled_mask = F.max_pool1d(mask.float().unsqueeze(1), kernel_size=2, stride=2).squeeze(1).long()
        u, attn_weights = self.pool(seq_out, mask=pooled_mask)
        u = self.out_norm(u)
        return u, attn_weights
