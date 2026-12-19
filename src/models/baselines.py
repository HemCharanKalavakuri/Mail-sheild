from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel

from src.data.url_features import CHAR_VOCAB_SIZE, PAD_IDX
from src.models.attention import AdditiveAttentionPooling


class CNNLSTMBaseline(nn.Module):
    """Baseline (i): CNN-LSTM on URL characters [10]."""

    def __init__(
        self,
        vocab_size: int = CHAR_VOCAB_SIZE,
        embed_dim: int = 64,
        conv_channels: int = 128,
        lstm_hidden: int = 128,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.conv = nn.Sequential(
            nn.Conv1d(embed_dim, conv_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )
        self.lstm = nn.LSTM(
            conv_channels, lstm_hidden, batch_first=True, bidirectional=False
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, url_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(url_ids).transpose(1, 2)
        x = self.conv(x).transpose(1, 2)
        out, (hn, _) = self.lstm(x)
        feat = hn[-1]
        return self.classifier(feat).squeeze(-1)


class GatedHighwayAttention(nn.Module):
    """Gated Highway Attention block for BiLSTM-GHA-CNN [7]."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.attn = AdditiveAttentionPooling(dim)
        self.transform = nn.Linear(dim, dim)
        self.gate = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        pooled, _ = self.attn(x, mask=mask)
        t = torch.relu(self.transform(pooled))
        g = torch.sigmoid(self.gate(pooled))
        return g * t + (1.0 - g) * pooled


class BiLSTMGHACNNBaseline(nn.Module):
    """Baseline (ii): BiLSTM-GHA-CNN on URL characters [7]."""

    def __init__(
        self,
        vocab_size: int = CHAR_VOCAB_SIZE,
        embed_dim: int = 128,
        conv_channels: int = 128,
        lstm_hidden: int = 128,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.bilstm = nn.LSTM(
            embed_dim, lstm_hidden, batch_first=True, bidirectional=True
        )
        dim = lstm_hidden * 2
        self.convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(dim, conv_channels, kernel_size=k, padding=k // 2),
                    nn.BatchNorm1d(conv_channels),
                    nn.GELU(),
                )
                for k in (3, 5)
            ]
        )
        self.gha = GatedHighwayAttention(conv_channels * 2)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(conv_channels * 2, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, url_ids: torch.Tensor) -> torch.Tensor:
        mask = (url_ids != PAD_IDX).long()
        lengths = mask.sum(dim=1)
        max_len = max(6, int(lengths.max().item()))
        url_ids = url_ids[:, :max_len]
        mask = mask[:, :max_len]
        x = self.embedding(url_ids)
        seq, _ = self.bilstm(x)
        seq_t = seq.transpose(1, 2)
        c = torch.cat([conv(seq_t) for conv in self.convs], dim=1).transpose(1, 2)
        pooled = self.gha(c, mask=mask)
        return self.classifier(pooled).squeeze(-1)


class CNNAttentionLSTMBaseline(nn.Module):
    """Baseline (v): CNN-Attention-LSTM on URL characters [16]."""

    def __init__(
        self,
        vocab_size: int = CHAR_VOCAB_SIZE,
        embed_dim: int = 96,
        conv_channels: int = 128,
        lstm_hidden: int = 128,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.conv = nn.Sequential(
            nn.Conv1d(embed_dim, conv_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(conv_channels),
            nn.GELU(),
            nn.Conv1d(conv_channels, conv_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(conv_channels),
            nn.GELU(),
        )
        self.lstm = nn.LSTM(
            conv_channels, lstm_hidden, batch_first=True, bidirectional=True
        )
        self.attn = AdditiveAttentionPooling(lstm_hidden * 2)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden * 2, 96),
            nn.GELU(),
            nn.Linear(96, 1),
        )

    def forward(self, url_ids: torch.Tensor) -> torch.Tensor:
        mask = (url_ids != PAD_IDX).long()
        lengths = mask.sum(dim=1)
        max_len = max(6, int(lengths.max().item()))
        url_ids = url_ids[:, :max_len]
        mask = mask[:, :max_len]
        x = self.embedding(url_ids).transpose(1, 2)
        x = self.conv(x).transpose(1, 2)
        seq, _ = self.lstm(x)
        pooled, _ = self.attn(seq, mask=mask)
        return self.classifier(pooled).squeeze(-1)


class BERTOnlyBaseline(nn.Module):
    """Baseline (iii): BERT-only message classifier [6]."""

    def __init__(
        self,
        bert_model_name: str = "google/bert_uncased_L-6_H-128_A-2",
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.bert = AutoModel.from_pretrained(bert_model_name)
        h = int(self.bert.config.hidden_size)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(h, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # Masked mean pooling over token embeddings
        mask = attention_mask.float().unsqueeze(-1)
        pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.classifier(pooled).squeeze(-1)
