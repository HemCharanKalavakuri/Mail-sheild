from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
CHECKPOINTS_DIR = ARTIFACTS_DIR / "checkpoints"
RESULTS_DIR = ARTIFACTS_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"


@dataclass
class ModelConfig:
    # URL Branch (Section III-B)
    url_max_len: int = 140
    url_char_embed_dim: int = 128
    url_cnn_kernels: tuple[int, ...] = (3, 5, 7)
    url_cnn_channels: int = 128          # 3 * 128 = 384 channels into BiLSTM
    url_lstm_hidden: int = 128           # Bidirectional -> 256-d
    url_lstm_layers: int = 1
    url_dropout: float = 0.2

    # Message Branch (Section III-C)
    bert_model_name: str = "google/bert_uncased_L-6_H-128_A-2"  # 6-layer BERT encoder
    msg_max_len: int = 128
    msg_lstm_hidden: int = 128           # Bidirectional -> 256-d
    msg_lstm_layers: int = 1
    msg_dropout: float = 0.2

    # Gated Fusion & Classifier (Section III-D)
    branch_dim: int = 256
    mlp_hidden_dim: int = 128
    classifier_dropout: float = 0.3

    # Inference (Section III-E)
    decision_threshold: float = 0.65
    warning_threshold: float = 0.35


@dataclass
class TrainingConfig:
    seed: int = 42
    batch_size: int = 64
    num_workers: int = 0

    # Paper optimizer & schedule (Section IV-C)
    weight_decay: float = 1e-4
    betas: tuple[float, float] = (0.9, 0.999)
    url_lr: float = 2e-4
    msg_lr: float = 5e-5
    head_lr: float = 2e-4
    focal_gamma: float = 2.0

    # Epochs (CPU-practical defaults; set freeze_epochs=10, total_epochs=60 for full paper schedule)
    url_pretrain_epochs: int = 4
    freeze_epochs: int = 3
    total_epochs: int = 10
    patience: int = 4
    grad_clip: float = 1.0

    # Modality robustness augmentation during joint training
    modality_dropout_prob: float = 0.10


@dataclass
class DataConfig:
    harmonised_total: int = 24000
    url_pretrain_total: int = 80000
    unseen_total: int = 6000
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    phishing_ratio: float = 0.43  # Slight class imbalance to reflect real traffic & test Focal Loss


@dataclass
class ProjectConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)


def ensure_dirs() -> None:
    for d in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        ARTIFACTS_DIR,
        CHECKPOINTS_DIR,
        RESULTS_DIR,
        PLOTS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
