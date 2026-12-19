from __future__ import annotations

import math
import re
from collections import Counter
from urllib.parse import urlparse

import numpy as np


# Printable ASCII 32..126 -> indices 2..96; 0 = <PAD>, 1 = <UNK>
PAD_IDX = 0
UNK_IDX = 1
CHAR_VOCAB_SIZE = 97  # 2 + (127 - 32) = 97

_URL_SCHEME_RE = re.compile(r"^https?://", re.IGNORECASE)
_EXTRACT_URL_RE = re.compile(
    r"(?:https?://|www\.)[^\s<>\"'\]\)]+|"
    r"\b(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
    r"(?:com|net|org|edu|gov|io|co|xyz|top|cc|ru|cn|tk|ml|ga|cf|gq|info|biz|app|dev|me|uk|de|fr|in|au|ca|br|jp|pl|online|site|club|live|shop|vip|click|link|work|icu)"
    r"(?:/[^\s<>\"'\]\)]*)?",
    re.IGNORECASE,
)
_IP_HOST_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$|^0x[0-9a-f]+$", re.IGNORECASE)

SUSPICIOUS_TLDS = {
    "xyz", "top", "cc", "tk", "ml", "ga", "cf", "gq", "club", "online",
    "site", "icu", "work", "click", "link", "vip", "buzz", "ru", "su", "pw",
    "info", "bid", "win", "loan", "stream", "download", "racing",
}
SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "adf.ly", "cutt.ly", "rb.gy", "shorturl.at", "tiny.cc", "rebrand.ly",
}
BRAND_KEYWORDS = (
    "paypal", "apple", "icloud", "microsoft", "office365", "outlook", "google",
    "gmail", "amazon", "netflix", "facebook", "instagram", "whatsapp", "chase",
    "wellsfargo", "bankofamerica", "citibank", "hsbc", "dhl", "fedex", "usps",
    "ups", "binance", "coinbase", "metamask", "steam", "adobe", "dropbox",
)
PHISH_KEYWORDS = (
    "login", "signin", "sign-in", "verify", "verification", "secure", "security",
    "update", "confirm", "account", "suspend", "locked", "wallet", "billing",
    "invoice", "password", "credential", "webscr", "cmd=", "auth", "recover",
)

LEXICAL_FEATURE_NAMES = [
    "url_len",
    "host_len",
    "path_len",
    "query_len",
    "num_dots",
    "num_hyphens",
    "num_underscores",
    "num_slashes",
    "num_question",
    "num_equal",
    "num_amp",
    "num_at",
    "num_percent",
    "digit_ratio",
    "host_digit_ratio",
    "num_subdomains",
    "has_ip_host",
    "has_punycode",
    "has_suspicious_tld",
    "is_shortener",
    "brand_in_url",
    "phish_keyword_count",
    "char_entropy",
    "https_token_in_host_or_path",
]


def clean_extracted_url(raw_url: str) -> str:
    url = raw_url.strip().rstrip(".,;:!?)\"'")
    return url


def extract_urls_from_text(text: str) -> list[str]:
    if not text:
        return []
    matches = _EXTRACT_URL_RE.findall(str(text))
    cleaned: list[str] = []
    seen: set[str] = set()
    for m in matches:
        u = clean_extracted_url(m)
        if len(u) >= 4 and "." in u:
            key = u.lower()
            if key not in seen:
                seen.add(key)
                cleaned.append(u)
    return cleaned


def canonicalize_url(url: str) -> str:
    """Strip http:// or https:// so all datasets share a uniform canonical format."""
    if not url:
        return ""
    u = str(url).strip()
    u = _URL_SCHEME_RE.sub("", u)
    return u


def _safe_urlparse(url: str):
    u = str(url).strip()
    if not u:
        return urlparse("http://")
    if not _URL_SCHEME_RE.match(u):
        u = "http://" + u
    try:
        return urlparse(u)
    except Exception:
        return urlparse("http://")


def extract_domain(url: str) -> str:
    parsed = _safe_urlparse(url)
    host = (parsed.hostname or "").lower().strip(".")
    if host.startswith("www."):
        host = host[4:]
    return host


def extract_registrable_domain(url: str) -> str:
    host = extract_domain(url)
    if not host or _IP_HOST_RE.match(host):
        return host
    parts = host.split(".")
    if len(parts) >= 2:
        # Handle common 2-level ccTLDs like co.uk, com.au, com.br
        if len(parts) >= 3 and parts[-2] in {"co", "com", "org", "net", "gov", "edu"} and len(parts[-1]) == 2:
            return ".".join(parts[-3:])
        return ".".join(parts[-2:])
    return host


def encode_url_chars(url: str, max_len: int = 180) -> np.ndarray:
    """Encode canonicalized URL characters into fixed-length integer array."""
    canon = canonicalize_url(url)[:max_len]
    arr = np.full((max_len,), PAD_IDX, dtype=np.int64)
    for i, ch in enumerate(canon):
        code = ord(ch)
        if 32 <= code <= 126:
            arr[i] = code - 30  # 32 -> 2, 126 -> 96
        else:
            arr[i] = UNK_IDX
    return arr


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def extract_lexical_features(url: str) -> np.ndarray:
    """Extract 24 scheme-invariant lexical URL features for XGBoost & risk attribution."""
    canon = canonicalize_url(url)
    if not canon:
        return np.zeros((len(LEXICAL_FEATURE_NAMES),), dtype=np.float32)

    parsed = _safe_urlparse(canon)
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    query = parsed.query or ""
    low = canon.lower()

    url_len = len(canon)
    host_len = len(host)
    path_len = len(path)
    query_len = len(query)

    digits_url = sum(c.isdigit() for c in canon)
    digits_host = sum(c.isdigit() for c in host)

    host_parts = [p for p in host.split(".") if p]
    tld = host_parts[-1] if host_parts else ""
    num_subdomains = max(0, len(host_parts) - 2)

    has_ip = 1.0 if _IP_HOST_RE.match(host) else 0.0
    has_punycode = 1.0 if "xn--" in host else 0.0
    has_suspicious_tld = 1.0 if tld in SUSPICIOUS_TLDS else 0.0
    is_shortener = 1.0 if host in SHORTENERS or extract_domain(canon) in SHORTENERS else 0.0
    brand_in_url = 1.0 if any(b in low for b in BRAND_KEYWORDS) else 0.0
    phish_kw_count = float(sum(1 for kw in PHISH_KEYWORDS if kw in low))
    https_token = 1.0 if ("https" in host or "https" in path.lower()) else 0.0

    feats = np.array(
        [
            float(url_len),
            float(host_len),
            float(path_len),
            float(query_len),
            float(canon.count(".")),
            float(canon.count("-")),
            float(canon.count("_")),
            float(canon.count("/")),
            float(canon.count("?")),
            float(canon.count("=")),
            float(canon.count("&")),
            float(canon.count("@")),
            float(canon.count("%")),
            float(digits_url / max(1, url_len)),
            float(digits_host / max(1, host_len)),
            float(num_subdomains),
            has_ip,
            has_punycode,
            has_suspicious_tld,
            is_shortener,
            brand_in_url,
            phish_kw_count,
            float(_shannon_entropy(canon)),
            https_token,
        ],
        dtype=np.float32,
    )
    return feats


def analyze_url_signals(url: str) -> list[str]:
    """Return human-readable risk signals observed in the URL."""
    if not url:
        return ["No URL present in message"]
    feats = extract_lexical_features(url)
    signals: list[str] = []
    if feats[16] > 0:
        signals.append("Raw IP address used as hostname")
    if feats[17] > 0:
        signals.append("Punycode/IDN homoglyph encoding detected (xn--)")
    if feats[18] > 0:
        signals.append("High-risk or abused top-level domain")
    if feats[19] > 0:
        signals.append("URL shortening service obscures final destination")
    if feats[20] > 0 and feats[21] > 0:
        signals.append("Brand name paired with credential/verification keywords")
    elif feats[21] >= 2:
        signals.append("Multiple phishing/credential keywords in URL")
    if feats[11] > 0:
        signals.append("Contains '@' symbol used for authority spoofing")
    if feats[15] >= 3:
        signals.append("Excessive subdomain nesting")
    if feats[23] > 0:
        signals.append("Misleading 'https' token inside domain or path")
    if feats[0] > 90 or feats[22] > 4.4:
        signals.append("Unusually long or high-entropy obfuscated URL")
    return signals
