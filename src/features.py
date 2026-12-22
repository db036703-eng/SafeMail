"""Feature extraction and Scikit-learn feature pipeline construction."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler

from src.preprocessing import TEXT_COLUMN, clean_raw_email, normalize_text

# Common phishing-related terms and phrases checked with word-boundary matching.
SUSPICIOUS_KEYWORDS: tuple[str, ...] = (
    "urgent",
    "immediately",
    "act now",
    "limited time",
    "verify",
    "verify your account",
    "confirm your identity",
    "account suspended",
    "suspended",
    "locked",
    "unauthorized",
    "unusual activity",
    "security alert",
    "click here",
    "reset your password",
    "password",
    "login",
    "log in",
    "update your payment",
    "credit card",
    "bank",
    "wire transfer",
    "invoice",
    "gift card",
    "claim your prize",
    "winner",
    "expire",
    "social security",
    "ssn",
    "otp",
    "one-time password",
)

URL_SHORTENERS: tuple[str, ...] = (
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "rb.gy",
    "buff.ly",
    "cutt.ly",
    "tiny.cc",
)

FEATURE_NAMES: list[str] = [
    "url_count",
    "link_count",
    "shortened_url_count",
    "ip_url_count",
    "suspicious_keyword_count",
    "email_length",
    "word_count",
    "exclamation_count",
    "digit_ratio",
    "uppercase_ratio",
    "special_char_count",
]

_URL_RE = re.compile(
    r"(?:https?://[^\s<>\"')\]]+|www\.[^\s<>\"')\]]+)",
    re.IGNORECASE,
)
_HTML_LINK_RE = re.compile(r"<a\b[^>]*\bhref\s*=\s*['\"]?[^'\"\s>]+", re.IGNORECASE)
_MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\((?:https?://|www\.)[^)\s]+\)", re.IGNORECASE)
_IP_URL_RE = re.compile(
    r"(?:https?://)(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?:/[^\s<>\"')\]]*)?",
    re.IGNORECASE,
)
_SHORTENER_PATTERN = re.compile(
    r"(?:https?://|www\.)?(?:"
    + "|".join(re.escape(domain) for domain in URL_SHORTENERS)
    + r")/\S*",
    re.IGNORECASE,
)
_KEYWORD_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (kw, re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE))
    for kw in SUSPICIOUS_KEYWORDS
]
_SPECIAL_CHARS = frozenset("$€£%@#")


def find_urls(text: str) -> list[str]:
    """Return all raw URLs (http://, https://, www.) found in text."""
    if not text:
        return []
    return _URL_RE.findall(text)


def find_links(text: str) -> list[str]:
    """Return HTML anchor hyperlinks and Markdown links found in text."""
    if not text:
        return []
    return _HTML_LINK_RE.findall(text) + _MARKDOWN_LINK_RE.findall(text)


def find_shortened_urls(text: str) -> list[str]:
    """Return links matching well-known URL shortening domains."""
    if not text:
        return []
    return _SHORTENER_PATTERN.findall(text)


def find_ip_urls(text: str) -> list[str]:
    """Return URLs that use raw IPv4 addresses instead of domain names."""
    if not text:
        return []
    return _IP_URL_RE.findall(text)


def find_suspicious_keywords(text: str) -> list[str]:
    """Return unique phishing-related keywords/phrases found in text."""
    if not text:
        return []
    return [keyword for keyword, pattern in _KEYWORD_PATTERNS if pattern.search(text)]


def extract_features_from_text(text: Any) -> dict[str, float]:
    """Extract numerical phishing-indicator features from a single email.

    All returned feature values are strictly non-negative so the feature matrix
    remains compatible with classifiers such as Multinomial Naive Bayes.
    """
    cleaned = clean_raw_email(text)

    urls = find_urls(cleaned)
    links = find_links(cleaned)
    shortened_urls = find_shortened_urls(cleaned)
    ip_urls = find_ip_urls(cleaned)
    keywords = find_suspicious_keywords(cleaned)

    email_length = len(cleaned)
    word_count = len(cleaned.split())
    exclamation_count = cleaned.count("!")

    digit_count = sum(ch.isdigit() for ch in cleaned)
    digit_ratio = (digit_count / email_length) if email_length > 0 else 0.0

    alpha_chars = [ch for ch in cleaned if ch.isalpha()]
    uppercase_count = sum(ch.isupper() for ch in alpha_chars)
    uppercase_ratio = (uppercase_count / len(alpha_chars)) if alpha_chars else 0.0

    special_char_count = sum(ch in _SPECIAL_CHARS for ch in cleaned)

    return {
        "url_count": float(len(urls)),
        "link_count": float(len(links)),
        "shortened_url_count": float(len(shortened_urls)),
        "ip_url_count": float(len(ip_urls)),
        "suspicious_keyword_count": float(len(keywords)),
        "email_length": float(email_length),
        "word_count": float(word_count),
        "exclamation_count": float(exclamation_count),
        "digit_ratio": float(round(digit_ratio, 6)),
        "uppercase_ratio": float(round(uppercase_ratio, 6)),
        "special_char_count": float(special_char_count),
    }


def extract_warning_indicators(text: Any) -> dict[str, Any]:
    """Collect human-readable phishing warning indicators for UI display."""
    cleaned = clean_raw_email(text)
    urls = find_urls(cleaned)
    html_links = find_links(cleaned)
    shortened_urls = find_shortened_urls(cleaned)
    ip_urls = find_ip_urls(cleaned)
    suspicious_keywords = find_suspicious_keywords(cleaned)
    features = extract_features_from_text(cleaned)

    has_excessive_caps = features["uppercase_ratio"] >= 0.30 and features["word_count"] >= 5
    has_many_exclamations = features["exclamation_count"] >= 3
    has_currency_symbols = any(ch in "$€£" for ch in cleaned)

    warnings: list[str] = []
    if suspicious_keywords:
        warnings.append(
            f"Contains {len(suspicious_keywords)} suspicious keyword(s): "
            + ", ".join(f"'{kw}'" for kw in suspicious_keywords[:8])
        )
    if ip_urls:
        warnings.append(
            f"Contains {len(ip_urls)} URL(s) using a raw IP address instead of a domain name."
        )
    if shortened_urls:
        warnings.append(
            f"Contains {len(shortened_urls)} shortened URL(s), which can hide the destination."
        )
    if len(urls) >= 3:
        warnings.append(f"Contains a high number of URLs ({len(urls)}).")
    if html_links:
        warnings.append(
            f"Contains {len(html_links)} embedded HTML or Markdown hyperlink(s)."
        )
    if has_many_exclamations:
        warnings.append(
            f"Uses excessive exclamation marks ({int(features['exclamation_count'])})."
        )
    if has_excessive_caps:
        warnings.append(
            f"High proportion of uppercase letters ({features['uppercase_ratio'] * 100:.1f}%)."
        )
    if has_currency_symbols:
        warnings.append("Contains currency symbols ($, €, £) often seen in financial lures.")

    return {
        "urls": urls,
        "html_links": html_links,
        "shortened_urls": shortened_urls,
        "ip_urls": ip_urls,
        "suspicious_keywords": suspicious_keywords,
        "has_excessive_caps": has_excessive_caps,
        "has_many_exclamations": has_many_exclamations,
        "has_currency_symbols": has_currency_symbols,
        "warnings": warnings,
    }


def _to_text_list(X: Any) -> list[str]:
    """Convert Series, 1-column DataFrame, ndarray, list, or tuple into text list."""
    if isinstance(X, pd.DataFrame):
        if X.shape[1] == 0:
            return []
        series = X.iloc[:, 0]
        return [clean_raw_email(v) for v in series.tolist()]
    if isinstance(X, pd.Series):
        return [clean_raw_email(v) for v in X.tolist()]
    if isinstance(X, np.ndarray):
        flat = X.ravel() if X.ndim > 1 else X
        return [clean_raw_email(v) for v in flat.tolist()]
    return [clean_raw_email(v) for v in list(X)]


class EmailFeatureExtractor(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer extracting numerical features from raw emails.

    This transformer is stateless (`fit` does not inspect target labels or store
    dataset statistics), so it cannot leak information between train and test.
    """

    def fit(self, X: Any, y: Any = None) -> "EmailFeatureExtractor":
        return self

    def transform(self, X: Any) -> np.ndarray:
        texts = _to_text_list(X)
        rows = [
            [feats[name] for name in FEATURE_NAMES]
            for feats in (extract_features_from_text(text) for text in texts)
        ]
        return np.asarray(rows, dtype=float).reshape(len(texts), len(FEATURE_NAMES))

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(FEATURE_NAMES, dtype=object)


def build_feature_pipeline(
    max_features: int = 5000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 1,
) -> ColumnTransformer:
    """Build a leak-free ColumnTransformer combining TF-IDF and numeric features.

    Note:
        `MaxAbsScaler` is used for the numerical branch because all extracted
        features are non-negative counts/lengths/ratios, and scaling by the
        training maximum preserves non-negativity even on unseen emails shorter
        than the training minimum (required by MultinomialNB / ComplementNB).
    """
    tfidf_vectorizer = TfidfVectorizer(
        preprocessor=normalize_text,
        stop_words="english",
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,
        min_df=min_df,
    )

    numeric_pipeline = Pipeline(
        steps=[
            ("extractor", EmailFeatureExtractor()),
            ("scaler", MaxAbsScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("tfidf", tfidf_vectorizer, TEXT_COLUMN),
            ("numeric", numeric_pipeline, TEXT_COLUMN),
        ],
        remainder="drop",
    )
