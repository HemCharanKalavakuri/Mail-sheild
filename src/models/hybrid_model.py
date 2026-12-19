from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import ModelConfig
from src.models.message_branch import MessageBranch
from src.models.url_branch import URLBranch


class FocalLoss(nn.Module):
    """Binary Focal Loss (Eq. 3) computed stably from raw logits."""

    def __init__(
        self,
        gamma: float = 2.0,
        alpha_pos: float = 0.57,
        alpha_neg: float = 0.43,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.alpha_pos = alpha_pos
        self.alpha_neg = alpha_neg

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt = torch.exp(-bce)
        alpha_t = self.alpha_pos * targets + self.alpha_neg * (1.0 - targets)
        loss = alpha_t * ((1.0 - pt) ** self.gamma) * bce
        return loss.mean()


class GatedFusion(nn.Module):
    """Learned element-wise gated fusion (Eq. 2): g = sigma(W_g[u; m] + b_g), z = g*u + (1-g)*m."""

    def __init__(self, dim: int = 256) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim * 2, dim)

    def forward(self, u: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.sigmoid(self.gate_proj(torch.cat([u, m], dim=-1)))
        z = g * u + (1.0 - g) * m
        return z, g


class HybridPhishingDetector(nn.Module):
    """
    Proposed Dual-Branch Hybrid Framework (Section III):
      - URL Branch: Char Embedding (128-d) -> Multi-Scale CNN (3,5,7) -> BiLSTM (128) -> Attention -> u ∈ R^256
      - Message Branch: WordPiece -> 6-layer BERT -> BiLSTM (128) -> Attention -> m ∈ R^256
      - Fusion: Gated Fusion (or concat / single-branch for ablations)
      - Classifier: Two-Layer MLP (dropout=0.3) + Sigmoid logit
    """

    def __init__(
        self,
        cfg: ModelConfig | None = None,
        fusion_mode: str = "gated",
        use_attention: bool = True,
        initialize_pretrained: bool = True,
    ) -> None:
        super().__init__()
        cfg = cfg or ModelConfig()
        if fusion_mode not in {"gated", "concat", "url_only", "msg_only"}:
            raise ValueError(f"Unsupported fusion_mode: {fusion_mode}")

        self.cfg = cfg
        self.fusion_mode = fusion_mode
        self.use_attention = use_attention

        self.url_branch: URLBranch | None = None
        self.msg_branch: MessageBranch | None = None

        if fusion_mode in {"gated", "concat", "url_only"}:
            self.url_branch = URLBranch(
                embed_dim=cfg.url_char_embed_dim,
                kernels=cfg.url_cnn_kernels,
                cnn_channels=cfg.url_cnn_channels,
                lstm_hidden=cfg.url_lstm_hidden,
                lstm_layers=cfg.url_lstm_layers,
                dropout=cfg.url_dropout,
                use_attention=use_attention,
            )

        if fusion_mode in {"gated", "concat", "msg_only"}:
            self.msg_branch = MessageBranch(
                bert_model_name=cfg.bert_model_name,
                lstm_hidden=cfg.msg_lstm_hidden,
                lstm_layers=cfg.msg_lstm_layers,
                dropout=cfg.msg_dropout,
                use_attention=use_attention,
                initialize_pretrained=initialize_pretrained,
            )

        if fusion_mode == "gated":
            self.fusion = GatedFusion(cfg.branch_dim)
            clf_in_dim = cfg.branch_dim
        elif fusion_mode == "concat":
            self.concat_proj = nn.Sequential(
                nn.Linear(cfg.branch_dim * 2, cfg.branch_dim),
                nn.LayerNorm(cfg.branch_dim),
                nn.GELU(),
            )
            clf_in_dim = cfg.branch_dim
        else:
            clf_in_dim = cfg.branch_dim

        self.classifier = nn.Sequential(
            nn.Dropout(cfg.classifier_dropout),
            nn.Linear(clf_in_dim, cfg.mlp_hidden_dim),
            nn.LayerNorm(cfg.mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.classifier_dropout),
            nn.Linear(cfg.mlp_hidden_dim, 1),
        )

    def freeze_bert(self) -> None:
        if self.msg_branch is not None:
            self.msg_branch.freeze_bert()

    def unfreeze_bert(self) -> None:
        if self.msg_branch is not None:
            self.msg_branch.unfreeze_bert()

    def forward(
        self,
        url_ids: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor | None]:
        u = None
        m = None
        url_attn = None
        msg_attn = None
        gate = None

        if self.url_branch is not None:
            u, url_attn = self.url_branch(url_ids)
        if self.msg_branch is not None:
            m, msg_attn = self.msg_branch(input_ids, attention_mask)

        if self.fusion_mode == "gated":
            z, gate = self.fusion(u, m)
        elif self.fusion_mode == "concat":
            z = self.concat_proj(torch.cat([u, m], dim=-1))
        elif self.fusion_mode == "url_only":
            z = u
        else:
            z = m

        logits = self.classifier(z).squeeze(-1)
        return {
            "logits": logits,
            "gate": gate,
            "url_attn": url_attn,
            "msg_attn": msg_attn,
        }
