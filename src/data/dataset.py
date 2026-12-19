from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.config import (
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    DataConfig,
    ensure_dirs,
)
from src.data.download import download_all
from src.data.url_features import (
    canonicalize_url,
    encode_url_chars,
    extract_lexical_features,
    extract_registrable_domain,
    extract_urls_from_text,
)

GENERIC_BENIGN_MESSAGES = [
    "Hi, please see the updated link below and let me know if you have any questions.",
    "Sharing the document link we discussed earlier today. Thanks!",
    "Hello, here is the link to review the details at your convenience.",
    "Please check the attached reference link and confirm receipt.",
    "Following up with the direct link for your review.",
    "Here is the link you requested earlier.",
]

COMPROMISED_LOOKING_PATHS = [
    "docs.google.com/forms/d/e/1FAIpQLSd-verify-account/viewform",
    "sites.google.com/view/support-portal-login",
    "bit.ly/3xAccountVerify",
    "tinyurl.com/security-notice-24",
    "drive.google.com/file/d/1A9xInvoiceDoc/view",
    "onedrive.live.com/redir?resid=8492A1F9",
]

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_WS_RE = re.compile(r"\s+")


def _clean_text(text: str, max_chars: int = 1200) -> str:
    s = str(text or "")
    s = _HTML_TAG_RE.sub(" ", s)
    s = _MULTI_WS_RE.sub(" ", s).strip()
    return s[:max_chars]


def _load_messages() -> pd.DataFrame:
    """Load and deduplicate Email + SMS phishing datasets."""
    rows: list[dict] = []

    email_path = RAW_DATA_DIR / "Phishing_Email.csv"
    df_e = pd.read_csv(email_path)
    df_e = df_e.dropna(subset=["Email Text", "Email Type"])
    for _, r in df_e.iterrows():
        txt = _clean_text(r["Email Text"])
        if len(txt) < 12:
            continue
        label = 1 if str(r["Email Type"]).strip().lower().startswith("phishing") else 0
        rows.append({"text": txt, "label": label, "source": "email_corpus"})

    texts_path = RAW_DATA_DIR / "texts.json"
    with open(texts_path, "r", encoding="utf-8") as f:
        texts_data = json.load(f)
    for item in texts_data:
        txt = _clean_text(item.get("text", ""))
        if len(txt) < 12:
            continue
        label = int(item["label"])
        rows.append({"text": txt, "label": label, "source": "texts_corpus"})

    df = pd.DataFrame(rows)
    df["dedup_key"] = df["text"].str.lower().str.slice(0, 140)
    df = df.drop_duplicates(subset=["dedup_key"]).drop(columns=["dedup_key"]).reset_index(drop=True)
    return df


def _load_urls() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (in_dist_urls_df, unseen_urls_df) with strict domain separation."""
    # 1. Unseen pool: OpenPhish live feed + pirocheto test_url.parquet
    unseen_rows: list[dict] = []
    openphish_path = RAW_DATA_DIR / "openphish.txt"
    if openphish_path.exists():
        for line in openphish_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            u = canonicalize_url(line)
            if len(u) >= 5 and "." in u:
                unseen_rows.append({"url": u, "label": 1, "source": "openphish"})

    test_u_path = RAW_DATA_DIR / "test_url.parquet"
    df_test_u = pd.read_parquet(test_u_path)
    for _, r in df_test_u.iterrows():
        u = canonicalize_url(r["url"])
        lbl = 1 if str(r["status"]).strip().lower() == "phishing" else 0
        if len(u) >= 5 and "." in u:
            unseen_rows.append({"url": u, "label": lbl, "source": "pirocheto_test"})

    df_unseen_u = pd.DataFrame(unseen_rows).drop_duplicates(subset=["url"]).reset_index(drop=True)
    df_unseen_u["domain"] = df_unseen_u["url"].apply(extract_registrable_domain)
    unseen_domains = set(df_unseen_u["domain"].dropna())

    # 2. In-distribution pool: PhishBenignDataset.csv + pirocheto train_url.parquet
    in_rows: list[dict] = []
    train_u_path = RAW_DATA_DIR / "train_url.parquet"
    df_train_u = pd.read_parquet(train_u_path)
    for _, r in df_train_u.iterrows():
        u = canonicalize_url(r["url"])
        lbl = 1 if str(r["status"]).strip().lower() == "phishing" else 0
        if len(u) >= 5 and "." in u:
            in_rows.append({"url": u, "label": lbl, "source": "pirocheto_train"})

    pb_path = RAW_DATA_DIR / "PhishBenignDataset.csv"
    df_pb = pd.read_csv(pb_path)
    # Sample a large clean subset first to keep processing fast while preserving diversity
    df_pb_phish = df_pb[df_pb["label"] == 1].sample(n=min(100000, (df_pb["label"] == 1).sum()), random_state=42)
    df_pb_benign = df_pb[df_pb["label"] == 0].sample(n=min(120000, (df_pb["label"] == 0).sum()), random_state=42)
    df_pb_sub = pd.concat([df_pb_phish, df_pb_benign], ignore_index=True)

    for u_raw, lbl in zip(df_pb_sub["url"].astype(str), df_pb_sub["label"].astype(int)):
        u = canonicalize_url(u_raw)
        if len(u) >= 5 and "." in u:
            in_rows.append({"url": u, "label": int(lbl), "source": "phish_benign"})

    df_in_u = pd.DataFrame(in_rows).drop_duplicates(subset=["url"]).reset_index(drop=True)
    df_in_u["domain"] = df_in_u["url"].apply(extract_registrable_domain)
    # Enforce ZERO registrable domain overlap with unseen pool
    df_in_u = df_in_u[~df_in_u["domain"].isin(unseen_domains)].reset_index(drop=True)
    return df_in_u, df_unseen_u


def _assign_domain_disjoint_splits(
    df_urls: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> dict[str, pd.DataFrame]:
    """Partition URLs by registrable domain so no domain leaks across train/val/test."""
    rng = np.random.default_rng(seed)
    domains = np.unique(df_urls["domain"].astype(str).to_numpy()).copy()
    rng.shuffle(domains)

    n = len(domains)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_dom = set(domains[:n_train])
    val_dom = set(domains[n_train : n_train + n_val])
    test_dom = set(domains[n_train + n_val :])

    return {
        "train": df_urls[df_urls["domain"].isin(train_dom)].reset_index(drop=True),
        "val": df_urls[df_urls["domain"].isin(val_dom)].reset_index(drop=True),
        "test": df_urls[df_urls["domain"].isin(test_dom)].reset_index(drop=True),
    }


def _pair_messages_and_urls(
    df_msg: pd.DataFrame,
    df_url: pd.DataFrame,
    target_size: int,
    phishing_ratio: float,
    seed: int,
    allow_message_reuse: bool = False,
    hard_asymmetric_ratio: float = 0.0,
    forbidden_domains: set[str] | None = None,
) -> pd.DataFrame:
    """Create aligned message-URL pairs stratified by class."""
    rng = np.random.default_rng(seed)
    forbidden = forbidden_domains or set()

    msg_phish = df_msg[df_msg["label"] == 1].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    msg_benign = df_msg[df_msg["label"] == 0].sample(frac=1.0, random_state=seed).reset_index(drop=True)

    url_phish = df_url[df_url["label"] == 1].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    url_benign = df_url[df_url["label"] == 0].sample(frac=1.0, random_state=seed).reset_index(drop=True)

    n_phish = int(round(target_size * phishing_ratio))
    n_benign = target_size - n_phish

    if not allow_message_reuse:
        n_phish = min(n_phish, len(msg_phish))
        n_benign = min(n_benign, len(msg_benign))

    records: list[dict] = []

    # Build phishing pairs
    for i in range(n_phish):
        m_row = msg_phish.iloc[i % len(msg_phish)]
        u_row = url_phish.iloc[i % len(url_phish)]
        text = str(m_row["text"])
        url = str(u_row["url"])
        src = f"{m_row['source']}+{u_row['source']}"

        # Prefer naturally embedded URL if present and domain-disjoint
        embedded = extract_urls_from_text(text)
        if embedded and rng.random() < 0.35:
            cand = canonicalize_url(embedded[0])
            if 6 <= len(cand) <= 180 and extract_registrable_domain(cand) not in forbidden:
                url = cand

        # Optional hard asymmetric cases (stealth message + phishing URL, or phishing lure + benign/shortener URL)
        r_asym = rng.random()
        if hard_asymmetric_ratio > 0 and r_asym < hard_asymmetric_ratio:
            if r_asym < hard_asymmetric_ratio * 0.5:
                # Harmless wording paired with malicious URL
                text = str(rng.choice(GENERIC_BENIGN_MESSAGES))
                src = f"stealth_msg+{u_row['source']}"
            else:
                # Urgent phishing wording paired with compromised/shortened benign-looking URL
                url = str(rng.choice(COMPROMISED_LOOKING_PATHS))
                src = f"{m_row['source']}+compromised_url"

        records.append({"text": text, "url": url, "label": 1, "source": src})

    # Build legitimate pairs
    for i in range(n_benign):
        m_row = msg_benign.iloc[i % len(msg_benign)]
        u_row = url_benign.iloc[i % len(url_benign)]
        text = str(m_row["text"])
        url = str(u_row["url"])
        src = f"{m_row['source']}+{u_row['source']}"

        embedded = extract_urls_from_text(text)
        if embedded and rng.random() < 0.35:
            cand = canonicalize_url(embedded[0])
            if 6 <= len(cand) <= 180 and extract_registrable_domain(cand) not in forbidden:
                url = cand

        records.append({"text": text, "url": url, "label": 0, "source": src})

    out = pd.DataFrame(records).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return out


def prepare_datasets(cfg: DataConfig | None = None, force_download: bool = False) -> dict[str, Path]:
    ensure_dirs()
    download_all(force=force_download)
    cfg = cfg or DataConfig()

    print("[dataset] Loading and deduplicating messages...")
    df_msg = _load_messages()
    print(f"[dataset] Total unique messages: {len(df_msg)} (phish={(df_msg['label']==1).sum()}, benign={(df_msg['label']==0).sum()})")

    print("[dataset] Loading URLs with strict domain separation...")
    df_in_u, df_unseen_u = _load_urls()
    print(f"[dataset] In-dist URLs: {len(df_in_u)}, Unseen URLs: {len(df_unseen_u)}")

    # Split messages cleanly: reserve ~3,200 messages for unseen campaigns, rest for harmonised 70/15/15
    rng = np.random.default_rng(42)
    unseen_msg_idx = []
    harm_msg_idx = []
    for lbl in (0, 1):
        idxs = df_msg.index[df_msg["label"] == lbl].to_numpy().copy()
        rng.shuffle(idxs)
        n_unseen = int(len(idxs) * 0.16)  # ~16% held out for unseen campaigns (~3,100 messages)
        unseen_msg_idx.extend(idxs[:n_unseen].tolist())
        harm_msg_idx.extend(idxs[n_unseen:].tolist())

    df_msg_unseen = df_msg.loc[unseen_msg_idx].reset_index(drop=True)
    df_msg_harm = df_msg.loc[harm_msg_idx].reset_index(drop=True)

    # Split harmonised messages into 70/15/15 stratified by label & source
    train_msgs, val_msgs, test_msgs = [], [], []
    for (lbl, src), grp in df_msg_harm.groupby(["label", "source"]):
        grp = grp.sample(frac=1.0, random_state=42)
        n = len(grp)
        n_tr = int(n * cfg.train_ratio)
        n_va = int(n * cfg.val_ratio)
        train_msgs.append(grp.iloc[:n_tr])
        val_msgs.append(grp.iloc[n_tr : n_tr + n_va])
        test_msgs.append(grp.iloc[n_tr + n_va :])

    df_msg_train = pd.concat(train_msgs, ignore_index=True)
    df_msg_val = pd.concat(val_msgs, ignore_index=True)
    df_msg_test = pd.concat(test_msgs, ignore_index=True)

    # Split in-dist URLs domain-disjointly into train / val / test
    # First reserve URLs for large URL pretraining strictly from the train domain slice
    url_splits = _assign_domain_disjoint_splits(df_in_u, cfg.train_ratio, cfg.val_ratio, seed=42)

    # Build URL pretrain dataset strictly from train domains (zero leakage to val/test/unseen!)
    df_url_tr = url_splits["train"]
    n_pre_phish = min(int(cfg.url_pretrain_total * cfg.phishing_ratio), (df_url_tr["label"] == 1).sum())
    n_pre_benign = min(cfg.url_pretrain_total - n_pre_phish, (df_url_tr["label"] == 0).sum())
    df_url_pretrain = pd.concat(
        [
            df_url_tr[df_url_tr["label"] == 1].sample(n=n_pre_phish, random_state=42),
            df_url_tr[df_url_tr["label"] == 0].sample(n=n_pre_benign, random_state=42),
        ],
        ignore_index=True,
    ).sample(frac=1.0, random_state=42).reset_index(drop=True)

    # Build Harmonised Benchmark pairs (Train ~16.8k, Val ~3.6k, Test ~3.6k; zero message & domain overlap)
    n_train_target = int(cfg.harmonised_total * cfg.train_ratio)
    n_val_target = int(cfg.harmonised_total * cfg.val_ratio)
    n_test_target = cfg.harmonised_total - n_train_target - n_val_target

    unseen_domains = set(df_unseen_u["domain"].dropna())
    in_domains = set(df_in_u["domain"].dropna())

    df_harm_train = _pair_messages_and_urls(
        df_msg_train, url_splits["train"], n_train_target, cfg.phishing_ratio, seed=101,
        allow_message_reuse=True, hard_asymmetric_ratio=0.10, forbidden_domains=unseen_domains,
    )
    df_harm_val = _pair_messages_and_urls(
        df_msg_val, url_splits["val"], n_val_target, cfg.phishing_ratio, seed=202,
        allow_message_reuse=False, hard_asymmetric_ratio=0.04, forbidden_domains=unseen_domains,
    )
    df_harm_test = _pair_messages_and_urls(
        df_msg_test, url_splits["test"], n_test_target, cfg.phishing_ratio, seed=303,
        allow_message_reuse=False, hard_asymmetric_ratio=0.04, forbidden_domains=unseen_domains,
    )

    # Build Cross-Dataset Unseen Campaigns test set (zero message & zero domain overlap)
    df_unseen = _pair_messages_and_urls(
        df_msg_unseen, df_unseen_u, cfg.unseen_total, phishing_ratio=0.50, seed=404,
        allow_message_reuse=True, hard_asymmetric_ratio=0.22, forbidden_domains=in_domains,
    )

    outputs = {
        "url_pretrain": PROCESSED_DATA_DIR / "url_pretrain.parquet",
        "train": PROCESSED_DATA_DIR / "harmonised_train.parquet",
        "val": PROCESSED_DATA_DIR / "harmonised_val.parquet",
        "test": PROCESSED_DATA_DIR / "harmonised_test.parquet",
        "unseen": PROCESSED_DATA_DIR / "unseen_campaigns.parquet",
    }

    df_url_pretrain[["url", "label", "source"]].to_parquet(outputs["url_pretrain"], index=False)
    df_harm_train.to_parquet(outputs["train"], index=False)
    df_harm_val.to_parquet(outputs["val"], index=False)
    df_harm_test.to_parquet(outputs["test"], index=False)
    df_unseen.to_parquet(outputs["unseen"], index=False)

    for k, p in outputs.items():
        d = pd.read_parquet(p)
        print(f"[dataset] Saved {k:12s}: {len(d):6d} rows (phish={(d['label']==1).mean():.2%}) -> {p.name}")

    return outputs


class PhishingDualDataset(Dataset):
    """PyTorch Dataset returning pre-encoded URL characters and message text/tokens."""

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer,
        url_max_len: int = 180,
        msg_max_len: int = 128,
        modality_dropout_prob: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.texts = df["text"].astype(str).tolist()
        self.urls = df["url"].astype(str).tolist()
        self.sources = df["source"].astype(str).tolist() if "source" in df.columns else [""] * len(df)
        self.labels = df["label"].astype(np.float32).to_numpy()
        self.url_max_len = url_max_len
        self.modality_dropout_prob = modality_dropout_prob
        self.rng = np.random.default_rng(seed)

        # Pre-encode URL characters
        self.url_ids = np.stack([encode_url_chars(u, url_max_len) for u in self.urls], axis=0)

        # Batch-tokenize messages once upfront for fast CPU training
        enc = tokenizer(
            self.texts,
            padding="max_length",
            truncation=True,
            max_length=msg_max_len,
            return_tensors="np",
        )
        self.input_ids = enc["input_ids"].astype(np.int64)
        self.attention_mask = enc["attention_mask"].astype(np.int64)
        self.cls_id = int(tokenizer.cls_token_id or 101)
        self.sep_id = int(tokenizer.sep_token_id or 102)
        self.pad_id = int(tokenizer.pad_token_id or 0)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        url_seq = self.url_ids[idx].copy()
        inp_ids = self.input_ids[idx].copy()
        attn_mask = self.attention_mask[idx].copy()
        label = self.labels[idx]
        src = self.sources[idx]

        # Symmetric modality dropout so missing-URL and missing-message inputs stay well-calibrated
        # without ever masking the sole phishing clue in asymmetric hard pairs.
        if self.modality_dropout_prob > 0.0:
            r = self.rng.random()
            if r < self.modality_dropout_prob * 0.5 and not src.startswith("stealth_msg"):
                url_seq[:] = 0
            elif r < self.modality_dropout_prob and not src.endswith("compromised_url"):
                inp_ids[:] = self.pad_id
                inp_ids[0] = self.cls_id
                inp_ids[1] = self.sep_id
                attn_mask[:] = 0
                attn_mask[:2] = 1

        return {
            "url_ids": torch.from_numpy(url_seq),
            "input_ids": torch.from_numpy(inp_ids),
            "attention_mask": torch.from_numpy(attn_mask),
            "label": torch.tensor(label, dtype=torch.float32),
        }


class URLOnlyDataset(Dataset):
    """Dataset for URL-only pretraining and URL baselines."""

    def __init__(self, df: pd.DataFrame, url_max_len: int = 180) -> None:
        urls = df["url"].astype(str).tolist()
        self.url_ids = np.stack([encode_url_chars(u, url_max_len) for u in urls], axis=0)
        self.lengths = (self.url_ids != 0).sum(axis=1)
        self.labels = df["label"].astype(np.float32).to_numpy()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "url_ids": torch.from_numpy(self.url_ids[idx]),
            "label": torch.tensor(self.labels[idx], dtype=torch.float32),
        }


class BucketBatchSampler(torch.utils.data.Sampler):
    """Yield length-bucketed batches (randomly shuffled per epoch) to minimize padding overhead."""

    def __init__(self, lengths: np.ndarray, batch_size: int, seed: int = 42) -> None:
        self.lengths = np.asarray(lengths)
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        # Add small noise so batches vary slightly across epochs while keeping similar lengths together
        noisy = self.lengths + self.rng.uniform(-6.0, 6.0, size=len(self.lengths))
        order = np.argsort(noisy)
        batches = [order[i : i + self.batch_size].tolist() for i in range(0, len(order), self.batch_size)]
        self.rng.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size
