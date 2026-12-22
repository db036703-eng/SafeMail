"""Unit tests for data loading, cleaning, normalization, and validation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.preprocessing import (
    LABEL_COLUMN,
    TEXT_COLUMN,
    clean_raw_email,
    detect_columns,
    load_dataset,
    normalize_label,
    normalize_text,
    preprocess_dataframe,
    validate_email_input,
)


def test_clean_raw_email_preserves_urls_and_handles_missing() -> None:
    assert clean_raw_email(None) == ""
    assert clean_raw_email(float("nan")) == ""

    raw = "  Visit https://example.com/login &amp; verify!\r\nNow\x00  "
    cleaned = clean_raw_email(raw)
    assert "https://example.com/login" in cleaned
    assert "& verify!" in cleaned
    assert "\x00" not in cleaned
    assert "\r" not in cleaned


def test_normalize_text_lowercases_and_replaces_urls() -> None:
    text = "URGENT! Visit https://phish.test/login or contact admin@evil.example <b>Now</b>"
    normalized = normalize_text(text)
    assert normalized == normalized.lower()
    assert "urltoken" in normalized
    assert "emailtoken" in normalized
    assert "<b>" not in normalized
    assert "https://" not in normalized
    assert "!" not in normalized


def test_normalize_text_handles_empty_values() -> None:
    assert normalize_text("") == ""
    assert normalize_text("   ") == ""
    assert normalize_text(None) == ""


@pytest.mark.parametrize(
    ("raw_label", "expected"),
    [
        (0, 0),
        (1, 1),
        (0.0, 0),
        (1.0, 1),
        (False, 0),
        (True, 1),
        ("Safe Email", 0),
        ("safe", 0),
        ("ham", 0),
        ("Legitimate", 0),
        ("Phishing Email", 1),
        ("PHISHING", 1),
        ("spam", 1),
    ],
)
def test_normalize_label_valid_values(raw_label, expected: int) -> None:
    assert normalize_label(raw_label) == expected


@pytest.mark.parametrize("bad_label", [None, float("nan"), 2, -1, "unknown", ""])
def test_normalize_label_invalid_values(bad_label) -> None:
    with pytest.raises(ValueError):
        normalize_label(bad_label)


def test_detect_columns_supports_public_dataset_schemas() -> None:
    df_subha = pd.DataFrame({"Unnamed: 0": [0], "Email Text": ["hi"], "Email Type": ["Safe Email"]})
    assert detect_columns(df_subha) == ("Email Text", "Email Type")

    df_naser = pd.DataFrame({"text_combined": ["hello"], "label": [0]})
    assert detect_columns(df_naser) == ("text_combined", "label")

    df_custom = pd.DataFrame({"raw_msg": ["hello"], "target_col": [1]})
    assert detect_columns(df_custom, text_col="raw_msg", label_col="target_col") == (
        "raw_msg",
        "target_col",
    )

    with pytest.raises(ValueError):
        detect_columns(df_custom)


def test_preprocess_dataframe_cleans_and_deduplicates() -> None:
    df = pd.DataFrame(
        {
            "Email Text": [
                "Urgent! Verify your account at https://bad.example/login",
                "URGENT verify your account at https://bad.example/other",  # same normalized key
                None,
                "   ",
                "Meeting notes for Monday morning.",
                "Invalid label row text",
                "Valid safe row with missing label",
            ],
            "Email Type": [
                "Phishing Email",
                "Phishing Email",
                "Safe Email",
                "Safe Email",
                "Safe Email",
                "mystery",
                None,
            ],
        }
    )

    clean_df, stats = preprocess_dataframe(df)
    assert list(clean_df.columns) == [TEXT_COLUMN, LABEL_COLUMN]
    assert len(clean_df) == 2
    assert stats["dropped_missing_text"] == 1
    assert stats["dropped_missing_label"] == 1
    assert stats["dropped_empty_text"] == 1
    assert stats["dropped_invalid_labels"] == 1
    assert stats["dropped_duplicates"] == 1
    assert set(clean_df[LABEL_COLUMN].tolist()) == {0, 1}
    # Raw URL should remain preserved for feature extraction.
    assert "https://bad.example/login" in clean_df.loc[0, TEXT_COLUMN]


def test_preprocess_dataframe_rejects_single_class() -> None:
    df = pd.DataFrame({"text": ["hello one", "hello two"], "label": [0, 0]})
    with pytest.raises(ValueError, match="both Safe"):
        preprocess_dataframe(df)


def test_load_dataset_reads_csv_and_handles_missing_file(tmp_path) -> None:
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame({"text": ["a", "b"], "label": [0, 1]}).to_csv(csv_path, index=False)

    loaded = load_dataset(csv_path)
    assert len(loaded) == 2

    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "does_not_exist.csv")


def test_validate_email_input() -> None:
    assert validate_email_input("  Hello world  ") == "Hello world"
    with pytest.raises(ValueError):
        validate_email_input("   ")
    with pytest.raises(ValueError):
        validate_email_input(123)
