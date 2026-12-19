from __future__ import annotations

from pathlib import Path
import requests

from src.config import RAW_DATA_DIR, ensure_dirs


DATASET_URLS = {
    "train_url.parquet": "https://huggingface.co/datasets/pirocheto/phishing-url/resolve/main/data/train.parquet",
    "test_url.parquet": "https://huggingface.co/datasets/pirocheto/phishing-url/resolve/main/data/test.parquet",
    "Phishing_Email.csv": "https://huggingface.co/datasets/zefang-liu/phishing-email-dataset/resolve/main/Phishing_Email.csv",
    "PhishBenignDataset.csv": "https://huggingface.co/datasets/Mitake/PhishingURLsANDBenignURLs/resolve/main/PhishBenignDataset.csv",
    "texts.json": "https://huggingface.co/datasets/ealvaradob/phishing-dataset/resolve/main/texts.json",
    "openphish.txt": "https://openphish.com/feed.txt",
}


def download_all(force: bool = False) -> dict[str, Path]:
    ensure_dirs()
    paths: dict[str, Path] = {}
    for filename, url in DATASET_URLS.items():
        dst = RAW_DATA_DIR / filename
        if force or not dst.exists() or dst.stat().st_size == 0:
            print(f"[download] Fetching {filename} from {url} ...")
            with requests.get(url, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                with open(dst, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
        paths[filename] = dst
    return paths
