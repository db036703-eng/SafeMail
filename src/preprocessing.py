"""Data loading, validation, cleaning, and text normalization utilities."""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

import pandas as pd

# Standardized column names used internally across the pipeline.
TEXT_COLUMN = "text"
LABEL_COLUMN = "label"

LABEL_NAMES: dict[int, str] = {
    0: "Safe",
    1: "Phishing",
}

# Common column header variants found in public phishing email CSV datasets.
TEXT_COLUMN_ALIASES: tuple[str, ...] = (
    "text",
    "email text",
    "email_text",
    "text_combined",
    "body",
    "message",
    "content",
    "email",
)

LABEL_COLUMN_ALIASES: tuple[str, ...] = (
    "label",
    "email type",
    "email_type",
    "class",
    "target",
    "spam",
    "is_phishing",
    "category",
)

SAFE_LABELS: frozenset[str] = frozenset(
    {
        "0",
        "0.0",
        "false",
        "safe",
        "safe email",
        "legitimate",
        "ham",
        "benign",
        "not phishing",
        "normal",
    }
)

PHISHING_LABELS: frozenset[str] = frozenset(
    {
        "1",
        "1.0",
        "true",
        "phishing",
        "phishing email",
        "spam",
        "malicious",
        "scam",
        "fraud",
    }
)

_URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL_ADDR_PATTERN = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
_NON_WORD_PATTERN = re.compile(r"[^\w\s]")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_raw_email(text: Any) -> str:
    """Clean basic formatting issues while preserving URLs and HTML links.

    This representation is passed into numerical feature extraction so signals
    such as URL count, HTML anchor count, exclamation marks, and uppercase
    ratios remain intact.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""

    cleaned = str(text)
    cleaned = cleaned.replace("\x00", " ")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = html.unescape(cleaned)
    return cleaned.strip()


def normalize_text(text: Any) -> str:
    """Normalize email text for TF-IDF vectorization.

    Steps:
    1. Clean basic formatting issues and lowercase the text.
    2. Replace URLs and email addresses with generic placeholder tokens so
       TF-IDF learns structural presence rather than memorizing unique URLs.
    3. Remove HTML tags and punctuation.
    4. Collapse repeated whitespace into single spaces.
    """
    cleaned = clean_raw_email(text).lower()
    if not cleaned:
        return ""

    # Replace URLs before stripping HTML tags so href URLs inside tags are tokenized.
    cleaned = _URL_PATTERN.sub(" urltoken ", cleaned)
    cleaned = _EMAIL_ADDR_PATTERN.sub(" emailtoken ", cleaned)
    cleaned = _HTML_TAG_PATTERN.sub(" ", cleaned)
    cleaned = _NON_WORD_PATTERN.sub(" ", cleaned)
    cleaned = _WHITESPACE_PATTERN.sub(" ", cleaned)
    return cleaned.strip()


def normalize_label(value: Any) -> int:
    """Map raw dataset label values to binary integers (0=Safe, 1=Phishing).

    Raises:
        ValueError: If the label value cannot be recognized.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        raise ValueError("Label value is missing.")

    if isinstance(value, bool):
        return int(value)

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value == 0:
            return 0
        if value == 1:
            return 1
        raise ValueError(f"Unsupported numeric label: {value!r}. Expected 0 or 1.")

    normalized = _WHITESPACE_PATTERN.sub(" ", str(value).strip().lower())
    if normalized in SAFE_LABELS:
        return 0
    if normalized in PHISHING_LABELS:
        return 1

    raise ValueError(
        f"Unrecognized label value: {value!r}. "
        "Supported safe/phishing values include 0/1, 'Safe Email'/'Phishing Email', "
        "and 'ham'/'spam'."
    )


def _match_column_alias(columns: list[str], aliases: tuple[str, ...]) -> str | None:
    """Find the first column matching a known alias (case-insensitive)."""
    lower_map = {col.strip().lower(): col for col in columns}
    for alias in aliases:
        if alias in lower_map:
            return lower_map[alias]
    return None


def detect_columns(
    df: pd.DataFrame,
    text_col: str | None = None,
    label_col: str | None = None,
) -> tuple[str, str]:
    """Resolve the email text and label column names in a DataFrame.

    Explicitly supplied names take precedence and are validated. Otherwise,
    common public dataset column names are auto-detected.
    """
    columns = list(df.columns)

    if text_col is not None:
        if text_col not in columns:
            raise ValueError(
                f"Specified text column '{text_col}' not found. "
                f"Available columns: {columns}"
            )
        resolved_text = text_col
    else:
        resolved_text = _match_column_alias(columns, TEXT_COLUMN_ALIASES)
        if resolved_text is None:
            raise ValueError(
                "Could not auto-detect the email text column. "
                f"Available columns: {columns}. "
                "Please pass --text-col explicitly."
            )

    if label_col is not None:
        if label_col not in columns:
            raise ValueError(
                f"Specified label column '{label_col}' not found. "
                f"Available columns: {columns}"
            )
        resolved_label = label_col
    else:
        resolved_label = _match_column_alias(columns, LABEL_COLUMN_ALIASES)
        if resolved_label is None:
            raise ValueError(
                "Could not auto-detect the label column. "
                f"Available columns: {columns}. "
                "Please pass --label-col explicitly."
            )

    if resolved_text == resolved_label:
        raise ValueError(
            f"Text column and label column cannot be the same ('{resolved_text}')."
        )

    return resolved_text, resolved_label


def load_dataset(
    csv_path: str | Path,
    text_col: str | None = None,
    label_col: str | None = None,
) -> pd.DataFrame:
    """Load a CSV email dataset and validate that required columns exist."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: '{path}'. "
            "Download a public phishing email CSV (see data/README.md) "
            "and pass its path using --data."
        )
    if not path.is_file():
        raise ValueError(f"Dataset path is not a file: '{path}'.")

    # Try UTF-8 first, then fall back to Latin-1 for older email corpora.
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Dataset file is empty: '{path}'.") from exc

    if df.empty:
        raise ValueError(f"Dataset file contains no rows: '{path}'.")

    detect_columns(df, text_col=text_col, label_col=label_col)
    return df


def preprocess_dataframe(
    df: pd.DataFrame,
    text_col: str | None = None,
    label_col: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean, validate, standardize, and deduplicate a raw email DataFrame.

    Returns:
        A tuple of `(cleaned_df, stats)` where `cleaned_df` contains standardized
        `text` (URLs/HTML preserved for feature extraction) and integer `label`
        (`0` = Safe, `1` = Phishing) columns.
    """
    if df is None or df.empty:
        raise ValueError("Input DataFrame is empty.")

    resolved_text, resolved_label = detect_columns(
        df, text_col=text_col, label_col=label_col
    )

    stats: dict[str, Any] = {
        "detected_text_col": resolved_text,
        "detected_label_col": resolved_label,
        "initial_rows": int(len(df)),
        "dropped_missing_text": 0,
        "dropped_missing_label": 0,
        "dropped_invalid_labels": 0,
        "dropped_empty_text": 0,
        "dropped_duplicates": 0,
    }

    work = df[[resolved_text, resolved_label]].copy()
    work.columns = [TEXT_COLUMN, LABEL_COLUMN]

    # 1. Drop missing text rows.
    missing_text_mask = work[TEXT_COLUMN].isna()
    stats["dropped_missing_text"] = int(missing_text_mask.sum())
    work = work.loc[~missing_text_mask].copy()

    # 2. Drop missing label rows.
    missing_label_mask = work[LABEL_COLUMN].isna()
    stats["dropped_missing_label"] = int(missing_label_mask.sum())
    work = work.loc[~missing_label_mask].copy()

    # 3. Clean raw email text while preserving URLs and HTML links.
    work[TEXT_COLUMN] = work[TEXT_COLUMN].map(clean_raw_email)
    empty_text_mask = work[TEXT_COLUMN].str.len() == 0
    stats["dropped_empty_text"] = int(empty_text_mask.sum())
    work = work.loc[~empty_text_mask].copy()

    # 4. Normalize labels consistently to 0 (Safe) / 1 (Phishing).
    parsed_labels: list[int | None] = []
    invalid_count = 0
    for val in work[LABEL_COLUMN]:
        try:
            parsed_labels.append(normalize_label(val))
        except ValueError:
            parsed_labels.append(None)
            invalid_count += 1

    stats["dropped_invalid_labels"] = invalid_count
    work[LABEL_COLUMN] = parsed_labels
    work = work.dropna(subset=[LABEL_COLUMN]).copy()
    work[LABEL_COLUMN] = work[LABEL_COLUMN].astype(int)

    # 5. Deduplicate using normalized text so near-identical emails do not leak
    #    across the train/test split.
    work["_dedup_key"] = work[TEXT_COLUMN].map(normalize_text)
    before_dedup = len(work)
    work = work.drop_duplicates(subset=["_dedup_key"], keep="first").copy()
    stats["dropped_duplicates"] = int(before_dedup - len(work))
    work = work.drop(columns=["_dedup_key"]).reset_index(drop=True)

    if work.empty:
        raise ValueError(
            "No valid rows remained after preprocessing. Check your dataset columns "
            "and label values."
        )

    class_counts = work[LABEL_COLUMN].value_counts().to_dict()
    stats["final_rows"] = int(len(work))
    stats["class_counts"] = {
        LABEL_NAMES.get(int(k), str(k)): int(v) for k, v in sorted(class_counts.items())
    }

    if len(class_counts) < 2:
        raise ValueError(
            "Dataset must contain both Safe (0) and Phishing (1) examples after "
            f"preprocessing. Found class counts: {stats['class_counts']}"
        )

    return work, stats


def validate_email_input(email_text: Any) -> str:
    """Validate and clean a single email text submitted for prediction."""
    if not isinstance(email_text, str):
        raise ValueError("Email input must be a text string.")

    cleaned = clean_raw_email(email_text)
    if not cleaned:
        raise ValueError("Please enter non-empty email text before analyzing.")

    return cleaned
