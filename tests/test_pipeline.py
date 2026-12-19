from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ModelConfig
from src.data.url_features import (
    canonicalize_url,
    encode_url_chars,
    extract_lexical_features,
    extract_registrable_domain,
    extract_urls_from_text,
)
from src.models.attention import AdditiveAttentionPooling
from src.models.hybrid_model import FocalLoss, GatedFusion, HybridPhishingDetector


class TestPhishingPipeline(unittest.TestCase):
    def test_url_extraction_and_canonicalization(self) -> None:
        msg = "Verify at https://PayPal-Alert.xyz/login?id=12 or visit www.example.com/help."
        urls = extract_urls_from_text(msg)
        self.assertEqual(len(urls), 2)
        self.assertEqual(canonicalize_url(urls[0]), "PayPal-Alert.xyz/login?id=12")
        self.assertEqual(
            extract_registrable_domain("https://sub.login.paypal.co.uk/auth"),
            "paypal.co.uk",
        )

    def test_lexical_features_and_char_encoding(self) -> None:
        feats = extract_lexical_features("http://192.168.1.1/paypal/login.php")
        self.assertEqual(feats.shape, (24,))
        self.assertEqual(feats[16], 1.0)  # has_ip_host
        self.assertEqual(feats[20], 1.0)  # brand_in_url
        arr = encode_url_chars("https://example.com/test", max_len=140)
        self.assertEqual(arr.shape, (140,))
        self.assertGreater(arr[0], 1)
        self.assertEqual(arr[-1], 0)

    def test_attention_mask_no_nan_on_all_pad(self) -> None:
        attn = AdditiveAttentionPooling(16)
        x = torch.randn(2, 10, 16)
        mask = torch.zeros(2, 10, dtype=torch.long)
        mask[0, :4] = 1
        pooled, weights = attn(x, mask=mask)
        self.assertEqual(pooled.shape, (2, 16))
        self.assertFalse(torch.isnan(pooled).any())
        self.assertTrue(torch.allclose(weights[1], torch.zeros(10)))

    def test_focal_loss_and_gated_fusion(self) -> None:
        crit = FocalLoss(gamma=2.0, alpha_pos=0.57, alpha_neg=0.43)
        logits = torch.tensor([3.0, -3.0], dtype=torch.float32)
        targets = torch.tensor([1.0, 0.0], dtype=torch.float32)
        loss = crit(logits, targets)
        self.assertGreater(loss.item(), 0.0)
        self.assertLess(loss.item(), 0.05)

        fusion = GatedFusion(256)
        u = torch.randn(4, 256)
        m = torch.randn(4, 256)
        z, g = fusion(u, m)
        self.assertEqual(z.shape, (4, 256))
        self.assertTrue(((g >= 0) & (g <= 1)).all())

    def test_hybrid_forward_modes(self) -> None:
        cfg = ModelConfig(url_max_len=64, msg_max_len=32)
        url_ids = torch.randint(2, 50, (2, 64))
        input_ids = torch.randint(100, 500, (2, 32))
        attention_mask = torch.ones((2, 32), dtype=torch.long)

        for mode in ("gated", "concat", "url_only", "msg_only"):
            model = HybridPhishingDetector(cfg, fusion_mode=mode, use_attention=True)
            out = model(url_ids=url_ids, input_ids=input_ids, attention_mask=attention_mask)
            self.assertEqual(out["logits"].shape, (2,))
            if mode == "gated":
                self.assertEqual(out["gate"].shape, (2, 256))


if __name__ == "__main__":
    unittest.main(verbosity=2)
