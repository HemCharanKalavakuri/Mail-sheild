from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoTokenizer

from src.config import CHECKPOINTS_DIR, ModelConfig
from src.data.url_features import (
    analyze_url_signals,
    canonicalize_url,
    encode_url_chars,
    extract_urls_from_text,
)
from src.models.hybrid_model import HybridPhishingDetector
from src.security.online_verifier import OnlineThreatVerifier, OnlineVerification


@dataclass
class URLPredictionDetail:
    url: str
    canonical_url: str
    phishing_probability: float
    url_branch_weight: float
    msg_branch_weight: float
    lexical_signals: list[str]


@dataclass
class PredictionResult:
    decision: str          # "BLOCK" | "WARNING" | "SAFE"
    classification: str    # "SPAM" | "NOT_SPAM" | "REVIEW"
    blocked: bool          # True iff model threshold or online evidence requires blocking
    threshold: float
    phishing_probability: float
    url_branch_weight: float
    msg_branch_weight: float
    extracted_urls: list[str]
    url_details: list[URLPredictionDetail]
    risk_summary: list[str]
    online_verification: list[OnlineVerification]

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "classification": self.classification,
            "blocked": self.blocked,
            "threshold": self.threshold,
            "phishing_probability": round(self.phishing_probability, 6),
            "url_branch_weight": round(self.url_branch_weight, 4),
            "msg_branch_weight": round(self.msg_branch_weight, 4),
            "extracted_urls": self.extracted_urls,
            "url_details": [asdict(d) for d in self.url_details],
            "risk_summary": self.risk_summary,
            "online_verification": [v.to_dict() for v in self.online_verification],
        }


class PhishingInferencePipeline:
    """
    Real-Time Inference Pipeline (Section III-E, Fig. 2):
      1. Parse incoming message text and extract any URLs
      2. Run URL and Message branches in parallel
      3. Combine via Gated Fusion -> phishing probability p
      4. Compare against threshold tau = 0.65 (Block URL & Alert User vs Pass/Warn)
    """

    def __init__(
        self,
        checkpoint_path: str | None = None,
        quantized_int8: bool = False,
        threshold: float | None = None,
    ) -> None:
        ckpt_path = checkpoint_path or str(CHECKPOINTS_DIR / "hybrid_best.pt")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg_dict = ckpt.get("model_cfg", {})
        self.cfg = ModelConfig(**cfg_dict) if cfg_dict else ModelConfig()
        self.threshold = float(threshold if threshold is not None else self.cfg.decision_threshold)

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.cfg.bert_model_name
        )
        model = HybridPhishingDetector(
            cfg=self.cfg,
            fusion_mode=ckpt.get("fusion_mode", "gated"),
            use_attention=ckpt.get("use_attention", True),
            initialize_pretrained=False,
        )
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        if quantized_int8:
            int8_path = CHECKPOINTS_DIR / "hybrid_int8.pt"
            model = torch.ao.quantization.quantize_dynamic(
                model, {nn.Linear, nn.LSTM}, dtype=torch.qint8
            )
            if int8_path.exists():
                model.load_state_dict(torch.load(int8_path, map_location="cpu", weights_only=False))
            model.eval()

        self.model = model
        self.online_verifier = OnlineThreatVerifier()

    @torch.no_grad()
    def predict(self, message: str = "", url: str | None = None) -> PredictionResult:
        msg_clean = (message or "").strip()
        extracted = extract_urls_from_text(msg_clean)
        if url and url.strip():
            u_clean = url.strip()
            if u_clean.lower() not in {e.lower() for e in extracted}:
                extracted = [u_clean] + extracted

        eval_urls = extracted if extracted else [""]

        # Encode message once and replicate across candidate URLs in the message
        enc = self.tokenizer(
            [msg_clean] * len(eval_urls),
            padding="max_length",
            truncation=True,
            max_length=self.cfg.msg_max_len,
            return_tensors="pt",
        )
        url_tensor = torch.stack(
            [torch.from_numpy(encode_url_chars(u, self.cfg.url_max_len)) for u in eval_urls],
            dim=0,
        )

        out = self.model(
            url_ids=url_tensor,
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
        )
        probs = torch.sigmoid(out["logits"]).cpu().numpy().tolist()
        if out["gate"] is not None:
            gate_means = out["gate"].mean(dim=-1).cpu().numpy().tolist()
        else:
            gate_means = [0.5] * len(eval_urls)

        details: list[URLPredictionDetail] = []
        for u, p, g in zip(eval_urls, probs, gate_means):
            details.append(
                URLPredictionDetail(
                    url=u or "(no URL detected)",
                    canonical_url=canonicalize_url(u),
                    phishing_probability=float(p),
                    url_branch_weight=float(g),
                    msg_branch_weight=float(1.0 - g),
                    lexical_signals=analyze_url_signals(u),
                )
            )

        best = max(details, key=lambda d: d.phishing_probability)
        max_p = best.phishing_probability
        online_results = self.online_verifier.verify_many(extracted)
        online_confirmed = any(v.status == "confirmed_malicious" for v in online_results)
        blocked = max_p >= self.threshold or online_confirmed

        if blocked:
            decision = "BLOCK"
        elif max_p >= self.cfg.warning_threshold:
            decision = "WARNING"
        else:
            decision = "SAFE"

        risk_summary: list[str] = []
        if blocked:
            if online_confirmed and max_p < self.threshold:
                risk_summary.append("A public threat-intelligence source confirmed at least one URL as malicious.")
            else:
                risk_summary.append(
                    f"Phishing probability {max_p:.1%} meets/exceeds block threshold ({self.threshold:.0%})."
                )
        elif decision == "WARNING":
            risk_summary.append(
                f"Moderate phishing score ({max_p:.1%}) below block threshold ({self.threshold:.0%}); pass with warning label."
            )
        else:
            risk_summary.append(
                f"Low phishing risk ({max_p:.1%}); message and URL appear legitimate."
            )

        if best.url_branch_weight >= 0.60:
            risk_summary.append(
                f"Gated fusion leaned on URL branch ({best.url_branch_weight:.0%} URL vs {best.msg_branch_weight:.0%} message)."
            )
        elif best.msg_branch_weight >= 0.60:
            risk_summary.append(
                f"Gated fusion leaned on Message branch ({best.msg_branch_weight:.0%} message vs {best.url_branch_weight:.0%} URL)."
            )
        else:
            risk_summary.append(
                f"Balanced fusion ({best.url_branch_weight:.0%} URL / {best.msg_branch_weight:.0%} message)."
            )

        for sig in best.lexical_signals:
            if sig != "No URL present in message":
                risk_summary.append(sig)

        for verification in online_results:
            for evidence in verification.evidence:
                risk_summary.append(f"Online check: {evidence}")

        return PredictionResult(
            decision=decision,
            classification=(
                "SPAM" if decision == "BLOCK"
                else "REVIEW" if decision == "WARNING"
                else "NOT_SPAM"
            ),
            blocked=blocked,
            threshold=self.threshold,
            phishing_probability=max_p,
            url_branch_weight=best.url_branch_weight,
            msg_branch_weight=best.msg_branch_weight,
            extracted_urls=extracted,
            url_details=details,
            risk_summary=risk_summary,
            online_verification=online_results,
        )
