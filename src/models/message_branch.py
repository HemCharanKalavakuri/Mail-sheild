from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel

from src.models.attention import AdditiveAttentionPooling, MaskedMeanPooling


class MessageBranch(nn.Module):
    """
    WordPiece Tokeniser -> 6-layer BERT Encoder -> BiLSTM (128 units) -> Attention Pooling (Section III-C).
    Produces m ∈ R^256.
    """

    def __init__(
        self,
        bert_model_name: str = "google/bert_uncased_L-6_H-128_A-2",
        lstm_hidden: int = 128,
        lstm_layers: int = 1,
        dropout: float = 0.2,
        use_attention: bool = True,
        initialize_pretrained: bool = True,
    ) -> None:
        super().__init__()
        if initialize_pretrained:
            self.bert = AutoModel.from_pretrained(bert_model_name)
        else:
            # Inference checkpoints contain the trained encoder weights. Build
            # only the architecture here; loading the hub's legacy .bin archive
            # can fail under newer PyTorch safe-unpickling defaults.
            bert_config = AutoConfig.from_pretrained(bert_model_name)
            self.bert = AutoModel.from_config(bert_config)
        bert_hidden = int(self.bert.config.hidden_size)
        self.bert_drop = nn.Dropout(dropout)

        self.bilstm = nn.LSTM(
            input_size=bert_hidden,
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

    def freeze_bert(self) -> None:
        for param in self.bert.parameters():
            param.requires_grad = False

    def unfreeze_bert(self) -> None:
        for param in self.bert.parameters():
            param.requires_grad = True

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Args:
            input_ids: (B, L_msg)
            attention_mask: (B, L_msg)
        Returns:
            m: (B, 256)
            attn_weights: (B, L_msg) or None
        """
        lengths = attention_mask.sum(dim=1)
        max_len = max(2, int(lengths.max().item()))
        input_ids = input_ids[:, :max_len]
        attention_mask = attention_mask[:, :max_len]

        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        seq = self.bert_drop(bert_out.last_hidden_state)  # (B, L, H_bert)
        lstm_out, _ = self.bilstm(seq)  # (B, L, 256)
        m, attn_weights = self.pool(lstm_out, mask=attention_mask)
        m = self.out_norm(m)
        return m, attn_weights
