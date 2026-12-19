from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any

import requests

from src.data.url_features import extract_domain


@dataclass
class OnlineVerification:
    """Evidence returned by public reputation services for one URL."""

    url: str
    status: str  # confirmed_malicious | suspicious | no_match | unavailable
    sources: list[str]
    evidence: list[str]
    checked: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class OnlineThreatVerifier:
    """Best-effort URL verification using public services.

    The verifier sends URLs, never the email body. A missing API key or a
    network failure is represented as ``unavailable`` instead of failing the
    whole email analysis.
    """

    def __init__(self, timeout: float = 4.0) -> None:
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "PhishGuard/1.0"})

    def verify(self, url: str) -> OnlineVerification:
        if not url.strip():
            return OnlineVerification(url, "no_match", [], ["No URL to verify."], False)

        evidence: list[str] = []
        sources: list[str] = []
        confirmed = False
        attempted = False

        # URLhaus has a public lookup endpoint and is particularly useful for
        # URLs already reported as malware/phishing. It may be unavailable in
        # restricted networks, so this is deliberately non-fatal.
        try:
            response = self.session.post(
                "https://urlhaus-api.abuse.ch/v1/url/",
                data={"url": url},
                timeout=self.timeout,
            )
            attempted = True
            if response.ok:
                data = response.json()
                if data.get("query_status") == "ok":
                    confirmed = True
                    sources.append("URLhaus")
                    threat = data.get("threat", "malicious URL")
                    evidence.append(f"URLhaus reports this URL ({threat}).")
        except (requests.RequestException, ValueError):
            pass

        # urlscan search is a second, independent public signal. It does not
        # itself prove abuse, so a hit is reported as suspicious rather than
        # automatically blocking the message.
        domain = extract_domain(url)
        if domain:
            try:
                response = self.session.get(
                    "https://urlscan.io/api/v1/search/",
                    params={"q": f"domain:{domain}"},
                    timeout=self.timeout,
                )
                attempted = True
                if response.ok:
                    results = response.json().get("results", [])
                    if results:
                        sources.append("urlscan.io")
                        evidence.append(
                            f"urlscan.io has {len(results)} public scan result(s) for {domain}."
                        )
            except (requests.RequestException, ValueError):
                pass

        if confirmed:
            status = "confirmed_malicious"
        elif sources:
            status = "suspicious"
        elif attempted:
            status = "no_match"
            evidence.append("No malicious match was found in the checked public sources.")
        else:
            status = "unavailable"
            evidence.append("Online reputation services were unavailable; model and URL signals were used.")

        return OnlineVerification(url, status, sources, evidence)

    def verify_many(self, urls: list[str]) -> list[OnlineVerification]:
        # Deduplicate and cap requests so a pasted email cannot cause an
        # unbounded number of external calls.
        unique: list[str] = []
        seen: set[str] = set()
        for url in urls[:5]:
            key = url.lower().strip()
            if key and key not in seen:
                seen.add(key)
                unique.append(url)
        return [self.verify(url) for url in unique]
