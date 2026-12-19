from __future__ import annotations

import torch
import torch.nn as nn


class AdditiveAttentionPooling(nn.Module):
    """Additive attention pooling (Eq. 1): alpha_t = softmax(v^T tanh(W h_t))."""

    def __init__(self, hidden_dim: int, attn_dim: int | None = None) -> None:
        super().__init__()
        attn_dim = attn_dim or hidden_dim
        self.proj = nn.Linear(hidden_dim, attn_dim)
        self.scorer = nn.Linear(attn_dim, 1, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden_states: (B, T, D)
            mask: (B, T) with 1 for valid tokens and 0 for padding
        Returns:
            pooled: (B, D)
            weights: (B, T)
        """
        scores = self.scorer(torch.tanh(self.proj(hidden_states))).squeeze(-1)  # (B, T)
        if mask is not None:
            valid = mask.bool()
            # Guard against completely empty sequences to avoid NaN softmax
            has_any = valid.any(dim=-1, keepdim=True)
            safe_valid = torch.where(has_any, valid, torch.ones_like(valid))
            scores = scores.masked_fill(~safe_valid, -1e4)
            weights = torch.softmax(scores, dim=-1)
            weights = weights * valid.float()
            denom = weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            weights = weights / denom
        else:
            weights = torch.softmax(scores, dim=-1)

        pooled = torch.bmm(weights.unsqueeze(1), hidden_states).squeeze(1)  # (B, D)
        return pooled, weights


class MaskedMeanPooling(nn.Module):
    """Mean pooling over non-padding positions (used for w/o attention ablation)."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if mask is None:
            return hidden_states.mean(dim=1), None
        m = mask.float().unsqueeze(-1)  # (B, T, 1)
        denom = m.sum(dim=1).clamp(min=1.0)
        pooled = (hidden_states * m).sum(dim=1) / denom
        return pooled, None
