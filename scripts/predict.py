from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.predictor import PhishingInferencePipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time Message + URL Phishing Detector CLI")
    parser.add_argument("--message", type=str, default="", help="Incoming email/SMS message text")
    parser.add_argument("--url", type=str, default=None, help="Optional explicit URL")
    parser.add_argument("--threshold", type=float, default=0.65, help="Decision threshold tau (default: 0.65)")
    parser.add_argument("--int8", action="store_true", help="Use INT8 dynamically quantized model")
    args = parser.parse_args()

    if not args.message and not args.url:
        parser.error("Provide at least --message or --url")

    pipe = PhishingInferencePipeline(quantized_int8=args.int8, threshold=args.threshold)
    res = pipe.predict(message=args.message, url=args.url)
    print(json.dumps(res.to_dict(), indent=2))


if __name__ == "__main__":
    main()
