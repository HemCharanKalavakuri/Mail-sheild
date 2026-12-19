from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CHECKPOINTS_DIR, PROCESSED_DATA_DIR, RESULTS_DIR, ProjectConfig, ensure_dirs
from src.data.dataset import BucketBatchSampler, PhishingDualDataset, URLOnlyDataset, prepare_datasets
from src.models.hybrid_model import HybridPhishingDetector
from src.training.evaluate import compute_classification_metrics, save_results_json
from src.training.quantize import benchmark_latency_ms, quantize_model_int8
from src.training.trainer import (
    predict_hybrid,
    pretrain_url_branch,
    set_seed,
    train_hybrid_model,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Proposed Dual-Branch Hybrid Phishing Detector")
    parser.add_argument("--epochs", type=int, default=10, help="Total joint training epochs (paper: 60)")
    parser.add_argument("--freeze-epochs", type=int, default=3, help="Initial BERT-frozen epochs (paper: 10)")
    parser.add_argument("--url-pretrain-epochs", type=int, default=4, help="URL branch pretraining epochs")
    parser.add_argument("--url-pretrain-samples", type=int, default=40000, help="URL pretrain subset size")
    parser.add_argument("--train-samples", type=int, default=0, help="Optional cap for joint-training rows (0 = all)")
    parser.add_argument("--val-samples", type=int, default=0, help="Optional cap for validation rows (0 = all)")
    parser.add_argument("--test-samples", type=int, default=0, help="Optional cap for test rows (0 = all)")
    parser.add_argument("--unseen-samples", type=int, default=0, help="Optional cap for unseen-campaign rows (0 = all)")
    parser.add_argument("--latency-runs", type=int, default=150, help="INT8 benchmark repetitions")
    parser.add_argument("--force-url-pretrain", action="store_true", help="Re-run URL pretraining even if cached")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ensure_dirs()
    cfg = ProjectConfig()
    cfg.training.total_epochs = args.epochs
    cfg.training.freeze_epochs = args.freeze_epochs
    cfg.training.url_pretrain_epochs = args.url_pretrain_epochs
    cfg.training.batch_size = args.batch_size
    cfg.training.seed = args.seed
    set_seed(args.seed)

    # Ensure processed datasets exist
    required = ["url_pretrain.parquet", "harmonised_train.parquet", "harmonised_val.parquet", "harmonised_test.parquet", "unseen_campaigns.parquet"]
    if not all((PROCESSED_DATA_DIR / f).exists() for f in required):
        prepare_datasets(cfg.data)

    df_url_pre = pd.read_parquet(PROCESSED_DATA_DIR / "url_pretrain.parquet")
    df_train = pd.read_parquet(PROCESSED_DATA_DIR / "harmonised_train.parquet")
    df_val = pd.read_parquet(PROCESSED_DATA_DIR / "harmonised_val.parquet")
    df_test = pd.read_parquet(PROCESSED_DATA_DIR / "harmonised_test.parquet")
    df_unseen = pd.read_parquet(PROCESSED_DATA_DIR / "unseen_campaigns.parquet")

    def cap(df: pd.DataFrame, count: int) -> pd.DataFrame:
        if count <= 0 or len(df) <= count:
            return df
        # Preserve both classes when making a small development checkpoint.
        parts = []
        for _, part in df.groupby("label"):
            parts.append(
                part.sample(
                    max(1, round(count * len(part) / len(df))),
                    random_state=args.seed,
                )
            )
        return pd.concat(parts, ignore_index=True).head(count)

    df_train = cap(df_train, args.train_samples)
    df_val = cap(df_val, args.val_samples)
    df_test = cap(df_test, args.test_samples)
    df_unseen = cap(df_unseen, args.unseen_samples)

    # Stage 1: URL Branch Pretraining on large domain-disjoint train URL corpus
    url_pre_path = CHECKPOINTS_DIR / "url_branch_pretrained.pt"
    if url_pre_path.exists() and not args.force_url_pretrain:
        print(f"=== Stage 1: Reusing cached URL branch weights from {url_pre_path.name} ===", flush=True)
        url_state = torch.load(url_pre_path, map_location="cpu", weights_only=False)
    elif cfg.training.url_pretrain_epochs > 0:
        print("=== Stage 1: URL Branch Pretraining ===", flush=True)
        if len(df_url_pre) > args.url_pretrain_samples:
            df_url_pre = df_url_pre.sample(n=args.url_pretrain_samples, random_state=args.seed).reset_index(drop=True)
        n_split = int(len(df_url_pre) * 0.9)
        ds_url_tr = URLOnlyDataset(df_url_pre.iloc[:n_split], cfg.model.url_max_len)
        ds_url_va = URLOnlyDataset(df_url_pre.iloc[n_split:], cfg.model.url_max_len)
        url_tr_sampler = BucketBatchSampler(ds_url_tr.lengths, batch_size=128, seed=args.seed)
        url_state = pretrain_url_branch(
            DataLoader(ds_url_tr, batch_sampler=url_tr_sampler),
            DataLoader(ds_url_va, batch_size=256, shuffle=False),
            cfg.model,
            cfg.training,
            save_path=url_pre_path,
        )
    else:
        url_state = None

    # Stage 2: Joint Dual-Branch Training
    print("=== Stage 2: Joint Dual-Branch Training ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.bert_model_name, local_files_only=True)
    ds_train = PhishingDualDataset(
        df_train, tokenizer, cfg.model.url_max_len, cfg.model.msg_max_len,
        modality_dropout_prob=cfg.training.modality_dropout_prob, seed=args.seed,
    )
    ds_val = PhishingDualDataset(df_val, tokenizer, cfg.model.url_max_len, cfg.model.msg_max_len)
    ds_test = PhishingDualDataset(df_test, tokenizer, cfg.model.url_max_len, cfg.model.msg_max_len)
    ds_unseen = PhishingDualDataset(df_unseen, tokenizer, cfg.model.url_max_len, cfg.model.msg_max_len)

    msg_lengths = ds_train.attention_mask.sum(axis=1)
    train_sampler = BucketBatchSampler(msg_lengths, batch_size=cfg.training.batch_size, seed=args.seed)
    train_loader = DataLoader(ds_train, batch_sampler=train_sampler)
    val_loader = DataLoader(ds_val, batch_size=128, shuffle=False)
    test_loader = DataLoader(ds_test, batch_size=128, shuffle=False)
    unseen_loader = DataLoader(ds_unseen, batch_size=128, shuffle=False)

    model = HybridPhishingDetector(cfg.model, fusion_mode="gated", use_attention=True)
    if url_state is not None and model.url_branch is not None:
        model.url_branch.load_state_dict(url_state)
        print("[train] Loaded pretrained URL branch weights.")

    n_params = sum(p.numel() for p in model.parameters())
    url_params = sum(p.numel() for p in model.url_branch.parameters()) if model.url_branch else 0
    msg_params = sum(p.numel() for p in model.msg_branch.parameters()) if model.msg_branch else 0
    print(f"[model] Params: total={n_params/1e6:.2f}M (URL={url_params/1e6:.2f}M, Msg={msg_params/1e6:.2f}M)")

    pos_freq = float((df_train["label"] == 1).mean())
    model, train_info = train_hybrid_model(
        model, train_loader, val_loader, cfg.training,
        pos_freq=pos_freq, use_focal_loss=True, checkpoint_name="hybrid_best.pt",
    )

    opt_thr = train_info["optimal_threshold"]
    y_test, p_test, g_test = predict_hybrid(model, test_loader)
    y_unseen, p_unseen, g_unseen = predict_hybrid(model, unseen_loader)

    test_m_05 = compute_classification_metrics(y_test, p_test, threshold=0.50)
    test_m_opt = compute_classification_metrics(y_test, p_test, threshold=opt_thr)
    test_m_65 = compute_classification_metrics(y_test, p_test, threshold=cfg.model.decision_threshold)
    unseen_m_opt = compute_classification_metrics(y_unseen, p_unseen, threshold=opt_thr)
    unseen_m_65 = compute_classification_metrics(y_unseen, p_unseen, threshold=cfg.model.decision_threshold)

    print(f"\n[eval] Harmonised Test (thr=0.50): Acc={test_m_05['accuracy']:.4f} F1={test_m_05['macro_f1']:.4f} AUC={test_m_05['auc']:.4f}")
    print(f"[eval] Harmonised Test (thr={opt_thr:.2f}): Acc={test_m_opt['accuracy']:.4f} F1={test_m_opt['macro_f1']:.4f} AUC={test_m_opt['auc']:.4f}")
    print(f"[eval] Harmonised Test (thr=0.65): Acc={test_m_65['accuracy']:.4f} F1={test_m_65['macro_f1']:.4f} AUC={test_m_65['auc']:.4f}")
    print(f"[eval] Unseen Campaigns (thr={opt_thr:.2f}): Acc={unseen_m_opt['accuracy']:.4f} F1={unseen_m_opt['macro_f1']:.4f} AUC={unseen_m_opt['auc']:.4f}")
    print(f"[eval] Unseen Campaigns (thr=0.65): Acc={unseen_m_65['accuracy']:.4f} F1={unseen_m_65['macro_f1']:.4f} AUC={unseen_m_65['auc']:.4f}")

    # Stage 3: INT8 Quantization & Latency Benchmark
    print("\n=== Stage 3: INT8 Quantization & Latency ===")
    fp32_mb = (CHECKPOINTS_DIR / "hybrid_best.pt").stat().st_size / (1024 * 1024)
    q_model, int8_mb = quantize_model_int8(model, CHECKPOINTS_DIR / "hybrid_int8.pt")
    runs = max(1, args.latency_runs)
    fp32_ms = benchmark_latency_ms(model, cfg.model.url_max_len, cfg.model.msg_max_len, warmup=min(10, runs), runs=runs)
    int8_ms = benchmark_latency_ms(q_model, cfg.model.url_max_len, cfg.model.msg_max_len, warmup=min(10, runs), runs=runs)

    q_y_test, q_p_test, _ = predict_hybrid(q_model, test_loader)
    q_y_unseen, q_p_unseen, _ = predict_hybrid(q_model, unseen_loader)
    q_test_m = compute_classification_metrics(q_y_test, q_p_test, threshold=opt_thr)
    q_unseen_m = compute_classification_metrics(q_y_unseen, q_p_unseen, threshold=opt_thr)

    print(f"[quant] FP32 size={fp32_mb:.2f} MB, latency={fp32_ms:.2f} ms")
    print(f"[quant] INT8 size={int8_mb:.2f} MB, latency={int8_ms:.2f} ms | Test Acc={q_test_m['accuracy']:.4f}, Unseen Acc={q_unseen_m['accuracy']:.4f}")

    summary = {
        "params_millions": {"total": n_params / 1e6, "url_branch": url_params / 1e6, "msg_branch": msg_params / 1e6},
        "optimal_threshold": opt_thr,
        "harmonised_test_thr_050": test_m_05,
        "harmonised_test_thr_opt": test_m_opt,
        "harmonised_test_thr_065": test_m_65,
        "unseen_campaigns_thr_opt": unseen_m_opt,
        "unseen_campaigns_thr_065": unseen_m_65,
        "quantization": {
            "fp32_size_mb": fp32_mb,
            "int8_size_mb": int8_mb,
            "fp32_latency_ms": fp32_ms,
            "int8_latency_ms": int8_ms,
            "int8_test_acc": q_test_m["accuracy"],
            "int8_unseen_acc": q_unseen_m["accuracy"],
        },
        "history": train_info["history"],
    }
    save_results_json(summary, RESULTS_DIR / "hybrid_summary.json")


if __name__ == "__main__":
    main()
