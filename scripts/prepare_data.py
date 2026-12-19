from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DataConfig
from src.data.dataset import prepare_datasets


def main() -> None:
    cfg = DataConfig()
    prepare_datasets(cfg=cfg, force_download=False)


if __name__ == "__main__":
    main()
