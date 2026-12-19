from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CHECKPOINTS_DIR, PLOTS_DIR, PROCESSED_DATA_DIR, RESULTS_DIR, ProjectConfig, ensure_dirs
from src.data.dataset import BucketBatchSampler, PhishingDualDataset, URLOnlyDataset, prepare_datasets
from src.data.url_features import extract_lexical_features
from src.models.baselines import (
    BERTOnlyBaseline,
    BiLSTMGHACNNBaseline,
    CNNAttentionLSTMBaseline,
    CNNLSTMBaseline,
)
from src.models.hybrid_model import FocalLoss, HybridPhishingDetector
from src.training.evaluate import (
    compute_classification_metrics,
    find_optimal_threshold,
    plot_benchmark_charts,
    save_results_json,
)
from src.training.trainer import predict_hybrid, set_seed, train_hybrid_model


def _train_url_baseline(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    unseen_loader: DataLoader,
    epochs: int = 8,
    lr: float = 5e-4,
) -> tuple[dict, dict]:
    print(f"\n--- Training URL Baseline: {name} ---", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    crit = FocalLoss(gamma=2.0, alpha_pos=0.57, alpha_neg=0.43)

    best_auc = -1.0
    best_state = copy.deepcopy(model.state_dict())

    @torch.no_grad()
    def _eval(loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
        model.eval()
        ys, ps = [], []
        for b in loader:
            p = torch.sigmoid(model(b["url_ids"])).numpy()
            ps.append(p)
            ys.append(b["label"].numpy())
        return np.concatenate(ys), np.concatenate(ps)

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tot = 0.0
        for b in train_loader:
            opt.zero_grad()
            loss = crit(model(b["url_ids"]), b["label"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.item())
        sched.step()
        yv, pv = _eval(val_loader)
        vm = compute_classification_metrics(yv, pv, 0.5)
        if vm["auc"] > best_auc:
            best_auc = vm["auc"]
            best_state = copy.deepcopy(model.state_dict())
        print(f"[{name}] Ep {ep}/{epochs} loss={tot/len(train_loader):.4f} val_acc={vm['accuracy']:.4f} val_auc={vm['auc']:.4f} ({time.time()-t0:.1f}s)", flush=True)

    model.load_state_dict(best_state)
    yv, pv = _eval(val_loader)
    thr = find_optimal_threshold(yv, pv)
    yt, pt = _eval(test_loader)
    yu, pu = _eval(unseen_loader)
    m_test = compute_classification_metrics(yt, pt, thr)
    m_unseen = compute_classification_metrics(yu, pu, thr)
    print(f"[{name}] Test Acc={m_test['accuracy']:.4f} F1={m_test['macro_f1']:.4f} AUC={m_test['auc']:.4f} | Unseen Acc={m_unseen['accuracy']:.4f}", flush=True)
    return m_test, m_unseen


def _train_bert_baseline(
    bert_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    unseen_loader: DataLoader,
    freeze_epochs: int = 2,
    total_epochs: int = 6,
) -> tuple[dict, dict]:
    print("\n--- Training Message Baseline: BERT-only ---", flush=True)
    model = BERTOnlyBaseline(bert_model_name=bert_name)
    for p in model.bert.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW(model.classifier.parameters(), lr=2e-4, weight_decay=1e-4)
    crit = FocalLoss(gamma=2.0, alpha_pos=0.57, alpha_neg=0.43)

    best_auc = -1.0
    best_state = copy.deepcopy(model.state_dict())

    @torch.no_grad()
    def _eval(loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
        model.eval()
        ys, ps = [], []
        for b in loader:
            p = torch.sigmoid(model(b["input_ids"], b["attention_mask"])).numpy()
            ps.append(p)
            ys.append(b["label"].numpy())
        return np.concatenate(ys), np.concatenate(ps)

    for ep in range(1, total_epochs + 1):
        if ep == freeze_epochs + 1:
            for p in model.bert.parameters():
                p.requires_grad = True
            opt = torch.optim.AdamW(
                [
                    {"params": model.bert.parameters(), "lr": 5e-5},
                    {"params": model.classifier.parameters(), "lr": 1.5e-4},
                ],
                weight_decay=1e-4,
            )
        t0 = time.time()
        model.train()
        if ep <= freeze_epochs:
            model.bert.eval()
        tot = 0.0
        for b in train_loader:
            opt.zero_grad()
            loss = crit(model(b["input_ids"], b["attention_mask"]), b["label"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.item())
        yv, pv = _eval(val_loader)
        vm = compute_classification_metrics(yv, pv, 0.5)
        if vm["auc"] > best_auc:
            best_auc = vm["auc"]
            best_state = copy.deepcopy(model.state_dict())
        print(f"[BERT-only] Ep {ep}/{total_epochs} loss={tot/len(train_loader):.4f} val_acc={vm['accuracy']:.4f} val_auc={vm['auc']:.4f} ({time.time()-t0:.1f}s)", flush=True)

    model.load_state_dict(best_state)
    yv, pv = _eval(val_loader)
    thr = find_optimal_threshold(yv, pv)
    yt, pt = _eval(test_loader)
    yu, pu = _eval(unseen_loader)
    m_test = compute_classification_metrics(yt, pt, thr)
    m_unseen = compute_classification_metrics(yu, pu, thr)
    print(f"[BERT-only] Test Acc={m_test['accuracy']:.4f} F1={m_test['macro_f1']:.4f} AUC={m_test['auc']:.4f} | Unseen Acc={m_unseen['accuracy']:.4f}", flush=True)
    return m_test, m_unseen


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full benchmark baselines & ablations")
    parser.add_argument("--ablation-epochs", type=int, default=6)
    parser.add_argument("--baseline-epochs", type=int, default=6)
    parser.add_argument("--url-samples", type=int, default=40000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ensure_dirs()
    cfg = ProjectConfig()
    set_seed(args.seed)

    required = ["url_pretrain.parquet", "harmonised_train.parquet", "harmonised_val.parquet", "harmonised_test.parquet", "unseen_campaigns.parquet"]
    if not all((PROCESSED_DATA_DIR / f).exists() for f in required):
        prepare_datasets(cfg.data)

    df_url_pre = pd.read_parquet(PROCESSED_DATA_DIR / "url_pretrain.parquet")
    df_train = pd.read_parquet(PROCESSED_DATA_DIR / "harmonised_train.parquet")
    df_val = pd.read_parquet(PROCESSED_DATA_DIR / "harmonised_val.parquet")
    df_test = pd.read_parquet(PROCESSED_DATA_DIR / "harmonised_test.parquet")
    df_unseen = pd.read_parquet(PROCESSED_DATA_DIR / "unseen_campaigns.parquet")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.bert_model_name)
    ds_train = PhishingDualDataset(df_train, tokenizer, cfg.model.url_max_len, cfg.model.msg_max_len, modality_dropout_prob=0.10, seed=args.seed)
    ds_val = PhishingDualDataset(df_val, tokenizer, cfg.model.url_max_len, cfg.model.msg_max_len)
    ds_test = PhishingDualDataset(df_test, tokenizer, cfg.model.url_max_len, cfg.model.msg_max_len)
    ds_unseen = PhishingDualDataset(df_unseen, tokenizer, cfg.model.url_max_len, cfg.model.msg_max_len)

    train_loader = DataLoader(
        ds_train,
        batch_sampler=BucketBatchSampler(ds_train.attention_mask.sum(axis=1), batch_size=64, seed=args.seed),
    )
    val_loader = DataLoader(ds_val, batch_size=128, shuffle=False)
    test_loader = DataLoader(ds_test, batch_size=128, shuffle=False)
    unseen_loader = DataLoader(ds_unseen, batch_size=128, shuffle=False)

    # Combined fair URL training set (same budget as Stage 1 URL pretrain + harmonised_train URLs)
    df_url_pre_sub = df_url_pre.sample(n=min(len(df_url_pre), args.url_samples), random_state=args.seed)
    df_url_all_tr = pd.concat(
        [df_url_pre_sub[["url", "label"]], df_train[["url", "label"]]], ignore_index=True
    ).drop_duplicates(subset=["url"]).reset_index(drop=True)
    ds_url_all = URLOnlyDataset(df_url_all_tr, cfg.model.url_max_len)
    url_tr_loader = DataLoader(
        ds_url_all,
        batch_sampler=BucketBatchSampler(ds_url_all.lengths, batch_size=128, seed=args.seed),
    )
    url_va_loader = DataLoader(URLOnlyDataset(df_val[["url", "label"]], cfg.model.url_max_len), batch_size=256, shuffle=False)
    url_te_loader = DataLoader(URLOnlyDataset(df_test[["url", "label"]], cfg.model.url_max_len), batch_size=256, shuffle=False)
    url_un_loader = DataLoader(URLOnlyDataset(df_unseen[["url", "label"]], cfg.model.url_max_len), batch_size=256, shuffle=False)

    main_results: dict[str, dict] = {}
    cross_dataset: dict[str, dict] = {}

    # 1. XGBoost Baseline [9]
    print("\n--- Training Baseline: XGBoost (Lexical URL Features) ---", flush=True)
    X_xgb_tr = np.stack([extract_lexical_features(u) for u in df_url_all_tr["url"].astype(str)], axis=0)
    y_xgb_tr = df_url_all_tr["label"].to_numpy()
    X_xgb_va = np.stack([extract_lexical_features(u) for u in df_val["url"].astype(str)], axis=0)
    y_xgb_va = df_val["label"].to_numpy()
    X_xgb_te = np.stack([extract_lexical_features(u) for u in df_test["url"].astype(str)], axis=0)
    y_xgb_te = df_test["label"].to_numpy()
    X_xgb_un = np.stack([extract_lexical_features(u) for u in df_unseen["url"].astype(str)], axis=0)
    y_xgb_un = df_unseen["label"].to_numpy()

    xgb = XGBClassifier(
        n_estimators=350, max_depth=7, learning_rate=0.08,
        subsample=0.85, colsample_bytree=0.85, eval_metric="logloss",
        random_state=args.seed, n_jobs=-1,
    )
    xgb.fit(X_xgb_tr, y_xgb_tr)
    xgb_thr = find_optimal_threshold(y_xgb_va, xgb.predict_proba(X_xgb_va)[:, 1])
    xgb_te = compute_classification_metrics(y_xgb_te, xgb.predict_proba(X_xgb_te)[:, 1], xgb_thr)
    xgb_un = compute_classification_metrics(y_xgb_un, xgb.predict_proba(X_xgb_un)[:, 1], xgb_thr)
    print(f"[XGBoost] Test Acc={xgb_te['accuracy']:.4f} F1={xgb_te['macro_f1']:.4f} AUC={xgb_te['auc']:.4f} | Unseen Acc={xgb_un['accuracy']:.4f}", flush=True)
    main_results["XGBoost"] = xgb_te
    cross_dataset["XGBoost"] = {"in_dist_acc": xgb_te["accuracy"], "cross_dataset_acc": xgb_un["accuracy"]}

    # 2-4. Neural URL Baselines
    for bname, bcls in [
        ("CNN-LSTM", CNNLSTMBaseline),
        ("CNN-Attn-LSTM", CNNAttentionLSTMBaseline),
        ("BiLSTM-GHA", BiLSTMGHACNNBaseline),
    ]:
        mt, mu = _train_url_baseline(
            bname, bcls(), url_tr_loader, url_va_loader, url_te_loader, url_un_loader,
            epochs=args.baseline_epochs,
        )
        main_results[bname] = mt
        cross_dataset[bname] = {"in_dist_acc": mt["accuracy"], "cross_dataset_acc": mu["accuracy"]}

    # 5. BERT-only Message Baseline
    mt_bert, mu_bert = _train_bert_baseline(
        cfg.model.bert_model_name, train_loader, val_loader, test_loader, unseen_loader,
        freeze_epochs=2, total_epochs=max(5, args.baseline_epochs - 2),
    )
    main_results["BERT-only"] = mt_bert
    cross_dataset["BERT-only"] = {"in_dist_acc": mt_bert["accuracy"], "cross_dataset_acc": mu_bert["accuracy"]}

    # 6. Proposed Hybrid (load best checkpoint from train_hybrid.py)
    ckpt_path = CHECKPOINTS_DIR / "hybrid_best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing {ckpt_path}; run scripts/train_hybrid.py first.")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    proposed = HybridPhishingDetector(cfg.model, fusion_mode="gated", use_attention=True)
    proposed.load_state_dict(ckpt["state_dict"])
    opt_thr = ckpt.get("optimal_threshold", 0.5)

    yt, pt, _ = predict_hybrid(proposed, test_loader)
    yu, pu, _ = predict_hybrid(proposed, unseen_loader)
    prop_te = compute_classification_metrics(yt, pt, opt_thr)
    prop_un = compute_classification_metrics(yu, pu, opt_thr)
    main_results["Proposed Hybrid"] = prop_te
    cross_dataset["Proposed Hybrid"] = {"in_dist_acc": prop_te["accuracy"], "cross_dataset_acc": prop_un["accuracy"]}

    # 7. Ablation Study (Table IV)
    print("\n=== Running Ablation Study ===", flush=True)
    ablation: dict[str, dict] = {
        "Full model": {"in_dist_acc": prop_te["accuracy"], "cross_dataset_acc": prop_un["accuracy"], "macro_f1": prop_te["macro_f1"], "auc": prop_te["auc"]},
    }

    url_pre_path = CHECKPOINTS_DIR / "url_branch_pretrained.pt"
    url_pre_state = torch.load(url_pre_path, map_location="cpu", weights_only=False) if url_pre_path.exists() else None
    pos_freq = float((df_train["label"] == 1).mean())

    ablation_specs = [
        ("w/o URL branch", "msg_only", True, True, "ablation_no_url.pt"),
        ("w/o message branch", "url_only", True, True, "ablation_no_msg.pt"),
        ("w/o gated fusion (concat)", "concat", True, True, "ablation_concat.pt"),
        ("w/o attention pooling", "gated", False, True, "ablation_no_attn.pt"),
        ("w/o focal loss (BCE)", "gated", True, False, "ablation_bce.pt"),
    ]

    abl_cfg = copy.deepcopy(cfg.training)
    abl_cfg.total_epochs = args.ablation_epochs
    abl_cfg.freeze_epochs = min(2, args.ablation_epochs // 2)

    for label_name, fmode, use_attn, use_focal, ckpt_name in ablation_specs:
        print(f"\n--- Ablation: {label_name} ---", flush=True)
        m_abl = HybridPhishingDetector(cfg.model, fusion_mode=fmode, use_attention=use_attn)
        if url_pre_state is not None and m_abl.url_branch is not None and use_attn:
            m_abl.url_branch.load_state_dict(url_pre_state)
        m_abl, info = train_hybrid_model(
            m_abl, train_loader, val_loader, abl_cfg,
            pos_freq=pos_freq, use_focal_loss=use_focal, checkpoint_name=ckpt_name,
        )
        thr_a = info["optimal_threshold"]
        yt_a, pt_a, _ = predict_hybrid(m_abl, test_loader)
        yu_a, pu_a, _ = predict_hybrid(m_abl, unseen_loader)
        mt_a = compute_classification_metrics(yt_a, pt_a, thr_a)
        mu_a = compute_classification_metrics(yu_a, pu_a, thr_a)
        ablation[label_name] = {
            "in_dist_acc": mt_a["accuracy"],
            "cross_dataset_acc": mu_a["accuracy"],
            "macro_f1": mt_a["macro_f1"],
            "auc": mt_a["auc"],
        }

    full_results = {
        "main_results": main_results,
        "cross_dataset": cross_dataset,
        "ablation": ablation,
    }
    save_results_json(full_results, RESULTS_DIR / "benchmark_results.json")
    plot_benchmark_charts(full_results, PLOTS_DIR)
    print("\n=== Benchmark & Ablation Summary Saved ===", flush=True)


if __name__ == "__main__":
    main()
