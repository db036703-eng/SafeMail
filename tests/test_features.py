"""Unit tests for feature extraction and Scikit-learn feature pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import (
    FEATURE_NAMES,
    EmailFeatureExtractor,
    build_feature_pipeline,
    extract_features_from_text,
    extract_warning_indicators,
    find_links,
    find_suspicious_keywords,
    find_urls,
)
from src.preprocessing import TEXT_COLUMN


def test_find_urls_and_links() -> None:
    text = (
        'Please visit https://example.com/a and www.test.org '
        'or <a href="http://192.168.1.5/login">click</a> '
        "and [docs](https://bit.ly/abc123)."
    )
    urls = find_urls(text)
    assert len(urls) >= 3
    assert any(u.startswith("https://example.com") for u in urls)
    assert any(u.startswith("www.test.org") for u in urls)

    links = find_links(text)
    assert len(links) == 2


def test_find_suspicious_keywords_respects_word_boundaries() -> None:
    assert "bank" in find_suspicious_keywords("Update your bank details immediately.")
    assert "bank" not in find_suspicious_keywords("We walked along the embankment.")


def test_extract_features_from_text_phishing_and_empty() -> None:
    phish = (
        "URGENT!!! Verify your account now at http://192.168.0.10/login "
        'and <a href="https://bit.ly/xyz">reset password</a> for $500!'
    )
    feats = extract_features_from_text(phish)
    assert list(feats.keys()) == FEATURE_NAMES
    assert all(value >= 0.0 for value in feats.values())
    assert feats["url_count"] >= 2
    assert feats["link_count"] == 1
    assert feats["shortened_url_count"] == 1
    assert feats["ip_url_count"] == 1
    assert feats["suspicious_keyword_count"] >= 3
    assert feats["exclamation_count"] == 4
    assert feats["email_length"] == len(phish)
    assert feats["special_char_count"] >= 1

    empty_feats = extract_features_from_text("")
    assert empty_feats["email_length"] == 0.0
    assert empty_feats["digit_ratio"] == 0.0
    assert empty_feats["uppercase_ratio"] == 0.0


def test_extract_warning_indicators() -> None:
    phish = (
        "URGENT SECURITY ALERT!!! Click here to verify your bank password: "
        "http://10.0.0.2/login https://bit.ly/123 https://evil.example/reset $100"
    )
    info = extract_warning_indicators(phish)
    assert len(info["warnings"]) >= 4
    assert info["has_many_exclamations"] is True
    assert info["has_currency_symbols"] is True
    assert len(info["ip_urls"]) == 1
    assert len(info["shortened_urls"]) == 1

    safe = "Hi Maria, please find the meeting agenda attached for tomorrow."
    safe_info = extract_warning_indicators(safe)
    assert safe_info["warnings"] == []


def test_email_feature_extractor_accepts_multiple_input_types() -> None:
    extractor = EmailFeatureExtractor()
    samples = ["Hello world", "URGENT https://bit.ly/test", None]

    for container in (
        samples,
        pd.Series(samples),
        pd.DataFrame({TEXT_COLUMN: samples}),
        np.array(samples, dtype=object),
    ):
        matrix = extractor.fit_transform(container)
        assert matrix.shape == (3, len(FEATURE_NAMES))
        assert matrix.dtype == float
        assert np.all(matrix >= 0.0)

    assert list(extractor.get_feature_names_out()) == FEATURE_NAMES


def test_build_feature_pipeline_outputs_non_negative_matrix() -> None:
    df = pd.DataFrame(
        {
            TEXT_COLUMN: [
                "Urgent! Verify your password at https://bit.ly/abc",
                "Weekly team meeting notes attached for Tuesday.",
                "Claim your prize now at http://192.168.1.9/win",
                "Lunch at noon near the office tomorrow?",
            ]
        }
    )
    ct = build_feature_pipeline(max_features=100, min_df=1)
    transformed = ct.fit_transform(df)
    assert transformed.shape[0] == 4
    assert transformed.shape[1] > len(FEATURE_NAMES)
    assert transformed.min() >= 0.0
