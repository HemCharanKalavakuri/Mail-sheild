from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auc = 0.0

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": acc,
        "macro_precision": prec,
        "macro_recall": rec,
        "macro_f1": f1,
        "auc": auc,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "threshold": float(threshold),
    }


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.30, 0.75, 46):
        f1 = f1_score(y_true, (y_prob >= thr).astype(int), average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr


def plot_benchmark_charts(results: dict, plots_dir: Path) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Main Benchmark Accuracy Comparison (Fig. 3 style)
    if "main_results" in results and results["main_results"]:
        models = list(results["main_results"].keys())
        accs = [results["main_results"][m]["accuracy"] * 100.0 for m in models]
        order = np.argsort(accs)
        models_s = [models[i] for i in order]
        accs_s = [accs[i] for i in order]

        fig, ax = plt.subplots(figsize=(8, 4.5))
        colors = ["#6c757d" if "Proposed" not in m else "#6f42c1" for m in models_s]
        bars = ax.barh(models_s, accs_s, color=colors, height=0.58)
        min_x = max(0.0, min(accs_s) - 3.0)
        ax.set_xlim(min_x, 100.5)
        ax.set_xlabel("Accuracy (%)")
        ax.set_title("Main Results on Harmonised Benchmark")
        for b, v in zip(bars, accs_s):
            ax.text(v + 0.12, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontsize=9)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(plots_dir / "fig3_main_accuracy.png", dpi=180)
        plt.close(fig)

    # 2. In-Distribution vs Cross-Dataset Unseen Campaigns (Fig. 4 style)
    if "cross_dataset" in results and results["cross_dataset"]:
        models = list(results["cross_dataset"].keys())
        in_d = [results["cross_dataset"][m]["in_dist_acc"] * 100.0 for m in models]
        unseen_d = [results["cross_dataset"][m]["cross_dataset_acc"] * 100.0 for m in models]

        x = np.arange(len(models))
        w = 0.36
        fig, ax = plt.subplots(figsize=(9, 4.8))
        b1 = ax.bar(x - w / 2, in_d, w, label="In-distribution", color="#adb5bd")
        b2 = ax.bar(x + w / 2, unseen_d, w, label="Unseen campaigns", color="#6f42c1")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15, ha="right")
        ax.set_ylim(0, 108)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("In-Distribution vs Cross-Dataset Accuracy (Unseen Campaigns)")
        ax.legend()
        for b in b1:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", fontsize=8)
        for b in b2:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(plots_dir / "fig4_cross_dataset.png", dpi=180)
        plt.close(fig)

    # 3. Ablation Study (Fig. 5 style)
    if "ablation" in results and results["ablation"]:
        cfgs = list(results["ablation"].keys())
        in_d = [results["ablation"][c]["in_dist_acc"] * 100.0 for c in cfgs]
        unseen_d = [results["ablation"][c]["cross_dataset_acc"] * 100.0 for c in cfgs]

        y = np.arange(len(cfgs))
        h = 0.36
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(y + h / 2, in_d, h, label="In-distribution", color="#adb5bd")
        ax.barh(y - h / 2, unseen_d, h, label="Unseen campaigns", color="#6f42c1")
        ax.set_yticks(y)
        ax.set_yticklabels(cfgs)
        ax.invert_yaxis()
        ax.set_xlim(0, 108)
        ax.set_xlabel("Accuracy (%)")
        ax.set_title("Ablation Study: Component Contribution")
        ax.legend()
        for yi, v1, v2 in zip(y, in_d, unseen_d):
            ax.text(v1 + 0.8, yi + h / 2, f"{v1:.2f}", va="center", fontsize=8)
            ax.text(v2 + 0.8, yi - h / 2, f"{v2:.2f}", va="center", fontsize=8)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(plots_dir / "fig5_ablation.png", dpi=180)
        plt.close(fig)


def save_results_json(results: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
