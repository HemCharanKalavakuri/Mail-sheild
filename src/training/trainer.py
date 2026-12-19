from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import CHECKPOINTS_DIR, ModelConfig, TrainingConfig
from src.models.hybrid_model import FocalLoss, HybridPhishingDetector
from src.models.url_branch import URLBranch
from src.training.evaluate import compute_classification_metrics, find_optimal_threshold


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(6)


def pretrain_url_branch(
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    model_cfg: ModelConfig,
    train_cfg: TrainingConfig,
    save_path: Path | None = None,
) -> dict[str, torch.Tensor]:
    """Pretrain the URLBranch on the large URL corpus for robust character representations."""
    branch = URLBranch(
        embed_dim=model_cfg.url_char_embed_dim,
        kernels=model_cfg.url_cnn_kernels,
        cnn_channels=model_cfg.url_cnn_channels,
        lstm_hidden=model_cfg.url_lstm_hidden,
        lstm_layers=model_cfg.url_lstm_layers,
        dropout=model_cfg.url_dropout,
    )
    head = nn.Sequential(
        nn.Dropout(model_cfg.classifier_dropout),
        nn.Linear(model_cfg.branch_dim, 64),
        nn.GELU(),
        nn.Linear(64, 1),
    )

    params = list(branch.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(
        params,
        lr=train_cfg.url_lr * 2.5,
        betas=train_cfg.betas,
        weight_decay=train_cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, train_cfg.url_pretrain_epochs)
    )
    criterion = FocalLoss(gamma=train_cfg.focal_gamma, alpha_pos=0.57, alpha_neg=0.43)

    best_state = copy.deepcopy(branch.state_dict())
    best_auc = -1.0

    for epoch in range(1, train_cfg.url_pretrain_epochs + 1):
        t0 = time.time()
        branch.train()
        head.train()
        total_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            optimizer.zero_grad()
            u, _ = branch(batch["url_ids"])
            logits = head(u).squeeze(-1)
            loss = criterion(logits, batch["label"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, train_cfg.grad_clip)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        msg = f"[url-pretrain] Epoch {epoch}/{train_cfg.url_pretrain_epochs} loss={total_loss / max(1, n_batches):.4f} ({time.time() - t0:.1f}s)"
        if val_loader is not None:
            branch.eval()
            head.eval()
            probs, ys = [], []
            with torch.no_grad():
                for batch in val_loader:
                    u, _ = branch(batch["url_ids"])
                    p = torch.sigmoid(head(u).squeeze(-1)).numpy()
                    probs.append(p)
                    ys.append(batch["label"].numpy())
            metrics = compute_classification_metrics(np.concatenate(ys), np.concatenate(probs), 0.5)
            msg += f" | val_acc={metrics['accuracy']:.4f} val_f1={metrics['macro_f1']:.4f} val_auc={metrics['auc']:.4f}"
            if metrics["auc"] > best_auc:
                best_auc = metrics["auc"]
                best_state = copy.deepcopy(branch.state_dict())
        else:
            best_state = copy.deepcopy(branch.state_dict())
        print(msg, flush=True)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, save_path)
    return best_state


@torch.no_grad()
def predict_hybrid(
    model: HybridPhishingDetector,
    loader: DataLoader,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    model.eval()
    probs_list, labels_list, gates_list = [], [], []
    for batch in loader:
        out = model(
            url_ids=batch["url_ids"],
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )
        probs = torch.sigmoid(out["logits"]).cpu().numpy()
        probs_list.append(probs)
        labels_list.append(batch["label"].cpu().numpy())
        if out["gate"] is not None:
            gates_list.append(out["gate"].mean(dim=-1).cpu().numpy())
    y_prob = np.concatenate(probs_list)
    y_true = np.concatenate(labels_list)
    gates = np.concatenate(gates_list) if gates_list else None
    return y_true, y_prob, gates


def train_hybrid_model(
    model: HybridPhishingDetector,
    train_loader: DataLoader,
    val_loader: DataLoader,
    train_cfg: TrainingConfig,
    pos_freq: float = 0.43,
    use_focal_loss: bool = True,
    checkpoint_name: str = "hybrid_best.pt",
) -> tuple[HybridPhishingDetector, dict]:
    """
    Train HybridPhishingDetector with:
      - AdamW + Cosine LR schedule
      - Differential learning rates (URL: 2e-4, BERT: 5e-5, Head: 2e-4)
      - Frozen BERT for initial `freeze_epochs`, then unfrozen
      - Focal Loss (gamma=2, inverse class frequency alpha) or BCE (for ablation)
    """
    if use_focal_loss:
        alpha_pos = 1.0 - pos_freq
        alpha_neg = pos_freq
        criterion: nn.Module = FocalLoss(
            gamma=train_cfg.focal_gamma, alpha_pos=alpha_pos, alpha_neg=alpha_neg
        )
    else:
        criterion = nn.BCEWithLogitsLoss()

    def build_optimizer(bert_unfrozen: bool) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
        groups = []
        if model.url_branch is not None:
            groups.append({"params": model.url_branch.parameters(), "lr": train_cfg.url_lr})
        if model.msg_branch is not None:
            if bert_unfrozen:
                groups.append({"params": model.msg_branch.bert.parameters(), "lr": train_cfg.msg_lr})
            non_bert_msg = [
                p for n, p in model.msg_branch.named_parameters() if not n.startswith("bert.")
            ]
            groups.append({"params": non_bert_msg, "lr": train_cfg.head_lr})

        head_params = list(model.classifier.parameters())
        if hasattr(model, "fusion"):
            head_params += list(model.fusion.parameters())
        if hasattr(model, "concat_proj"):
            head_params += list(model.concat_proj.parameters())
        groups.append({"params": head_params, "lr": train_cfg.head_lr})

        opt = torch.optim.AdamW(
            groups,
            betas=train_cfg.betas,
            weight_decay=train_cfg.weight_decay,
        )
        rem_epochs = max(
            1,
            (train_cfg.total_epochs - train_cfg.freeze_epochs)
            if bert_unfrozen
            else train_cfg.freeze_epochs,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rem_epochs)
        return opt, sched

    freeze_epochs = min(train_cfg.freeze_epochs, train_cfg.total_epochs)
    if model.msg_branch is not None and freeze_epochs > 0:
        model.freeze_bert()
        optimizer, scheduler = build_optimizer(bert_unfrozen=False)
        bert_is_unfrozen = False
    else:
        model.unfreeze_bert()
        optimizer, scheduler = build_optimizer(bert_unfrozen=True)
        bert_is_unfrozen = True

    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_val_metrics: dict = {}
    epochs_no_improve = 0
    history: list[dict] = []

    for epoch in range(1, train_cfg.total_epochs + 1):
        if not bert_is_unfrozen and epoch > freeze_epochs:
            print(f"[train] Epoch {epoch}: Unfreezing BERT encoder with lr={train_cfg.msg_lr}", flush=True)
            model.unfreeze_bert()
            optimizer, scheduler = build_optimizer(bert_unfrozen=True)
            bert_is_unfrozen = True

        t0 = time.time()
        model.train()
        if not bert_is_unfrozen and model.msg_branch is not None:
            model.msg_branch.bert.eval()

        total_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(
                url_ids=batch["url_ids"],
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            )
            loss = criterion(out["logits"], batch["label"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                train_cfg.grad_clip,
            )
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

        scheduler.step()

        y_true, y_prob, _ = predict_hybrid(model, val_loader)
        val_metrics = compute_classification_metrics(y_true, y_prob, threshold=0.5)
        score = 0.5 * val_metrics["macro_f1"] + 0.5 * val_metrics["auc"]
        dt = time.time() - t0
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / max(1, n_batches),
                "val_acc": val_metrics["accuracy"],
                "val_f1": val_metrics["macro_f1"],
                "val_auc": val_metrics["auc"],
                "seconds": dt,
            }
        )
        print(
            f"[train] Epoch {epoch:02d}/{train_cfg.total_epochs:02d} "
            f"loss={total_loss / max(1, n_batches):.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} "
            f"val_f1={val_metrics['macro_f1']:.4f} "
            f"val_auc={val_metrics['auc']:.4f} ({dt:.1f}s)",
            flush=True,
        )

        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_val_metrics = val_metrics
            epochs_no_improve = 0
            ckpt_path = CHECKPOINTS_DIR / checkpoint_name
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": best_state,
                    "model_cfg": model.cfg.__dict__,
                    "fusion_mode": model.fusion_mode,
                    "use_attention": model.use_attention,
                    "optimal_threshold": 0.5,
                    "val_metrics": best_val_metrics,
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if bert_is_unfrozen and epochs_no_improve >= train_cfg.patience:
                print(f"[train] Early stopping at epoch {epoch}", flush=True)
                break

    model.load_state_dict(best_state)
    # Compute optimal threshold on validation set as metadata alongside default 0.65
    y_val_true, y_val_prob, _ = predict_hybrid(model, val_loader)
    opt_thr = find_optimal_threshold(y_val_true, y_val_prob)

    ckpt_path = CHECKPOINTS_DIR / checkpoint_name
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "model_cfg": model.cfg.__dict__,
            "fusion_mode": model.fusion_mode,
            "use_attention": model.use_attention,
            "optimal_threshold": opt_thr,
            "val_metrics": best_val_metrics,
        },
        ckpt_path,
    )
    return model, {
        "checkpoint": str(ckpt_path),
        "optimal_threshold": opt_thr,
        "best_val": best_val_metrics,
        "history": history,
    }
