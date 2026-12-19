from __future__ import annotations

import os
import time
from pathlib import Path

import torch
import torch.nn as nn

from src.config import CHECKPOINTS_DIR
from src.models.hybrid_model import HybridPhishingDetector


def quantize_model_int8(
    model: HybridPhishingDetector,
    save_path: Path | None = None,
) -> tuple[nn.Module, float]:
    """
    Apply PyTorch dynamic INT8 quantization to Linear and LSTM layers (Section IV-D).
    Returns (quantized_model, size_mb).
    """
    model_cpu = model.cpu().eval()
    quantized = torch.ao.quantization.quantize_dynamic(
        model_cpu,
        {nn.Linear, nn.LSTM},
        dtype=torch.qint8,
    )
    save_path = save_path or (CHECKPOINTS_DIR / "hybrid_int8.pt")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(quantized.state_dict(), save_path)
    size_mb = os.path.getsize(save_path) / (1024 * 1024)
    return quantized, size_mb


@torch.no_grad()
def benchmark_latency_ms(
    model: nn.Module,
    url_max_len: int = 180,
    msg_max_len: int = 128,
    warmup: int = 50,
    runs: int = 300,
) -> float:
    """Measure single-sample CPU inference latency (ms) after warmup."""
    model.eval()
    url_ids = torch.randint(2, 60, (1, url_max_len), dtype=torch.long)
    input_ids = torch.randint(100, 1000, (1, msg_max_len), dtype=torch.long)
    attention_mask = torch.ones((1, msg_max_len), dtype=torch.long)

    for _ in range(warmup):
        _ = model(url_ids=url_ids, input_ids=input_ids, attention_mask=attention_mask)

    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model(url_ids=url_ids, input_ids=input_ids, attention_mask=attention_mask)
    dt = time.perf_counter() - t0
    return (dt / runs) * 1000.0
