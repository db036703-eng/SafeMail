"""Model construction, cross-validated selection, training, persistence, and prediction."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline

from src.evaluation import evaluate_model
from src.features import (
    build_feature_pipeline,
    extract_features_from_text,
    extract_warning_indicators,
)
from src.preprocessing import LABEL_COLUMN, LABEL_NAMES, TEXT_COLUMN, validate_email_input

DEFAULT_RANDOM_STATE = 42
DEFAULT_CV_SPLITS = 5
DEFAULT_MODEL_PATH = Path("models/safemail_model.joblib")
DEFAULT_METADATA_PATH = Path("models/model_metadata.json")

CV_METRIC_KEYS: tuple[str, ...] = ("accuracy", "precision", "recall", "f1_score")


def get_candidate_models(
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, BaseEstimator]:
    """Return candidate classifiers suited for sparse TF-IDF + numeric features."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
            class_weight="balanced",
        ),
        "Multinomial Naive Bayes": MultinomialNB(alpha=1.0),
        "Complement Naive Bayes": ComplementNB(alpha=1.0),
    }


def build_model_pipeline(
    classifier: BaseEstimator,
    max_features: int = 5000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 1,
) -> Pipeline:
    """Wrap the feature ColumnTransformer and a classifier in a single Pipeline."""
    return Pipeline(
        steps=[
            (
                "features",
                build_feature_pipeline(
                    max_features=max_features,
                    ngram_range=ngram_range,
                    min_df=min_df,
                ),
            ),
            ("classifier", classifier),
        ]
    )


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a reproducible stratified train/test split."""
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}.")
    if TEXT_COLUMN not in df.columns or LABEL_COLUMN not in df.columns:
        raise ValueError(
            f"DataFrame must contain '{TEXT_COLUMN}' and '{LABEL_COLUMN}' columns."
        )

    class_counts = df[LABEL_COLUMN].value_counts()
    if len(class_counts) < 2:
        raise ValueError("Cannot perform stratified split with fewer than 2 classes.")
    if int(class_counts.min()) < 2:
        raise ValueError(
            "Each class must have at least 2 samples for a stratified train/test split. "
            f"Got class counts: {class_counts.to_dict()}"
        )

    X = df[[TEXT_COLUMN]].copy()
    y = df[LABEL_COLUMN].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


def _resolve_min_df(n_train: int, min_df: int | None) -> int:
    """Choose a sensible default TF-IDF min_df based on training-set size."""
    if min_df is not None:
        return min_df
    return 2 if n_train >= 100 else 1


def _validate_cv_splits(y_train: pd.Series, cv_splits: int) -> None:
    """Validate that StratifiedKFold can run cleanly on the training labels."""
    if cv_splits < 2:
        raise ValueError(f"cv_splits must be at least 2, got {cv_splits}.")

    class_counts = y_train.value_counts()
    if len(class_counts) < 2:
        raise ValueError(
            "Training dataset must contain at least 2 classes for StratifiedKFold."
        )
    min_count = int(class_counts.min())
    if min_count < cv_splits:
        raise ValueError(
            f"Each class in the training set must have at least {cv_splits} samples "
            f"for {cv_splits}-fold StratifiedKFold. Got class counts: "
            f"{class_counts.to_dict()}"
        )


def cross_validate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: int = DEFAULT_CV_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
    max_features: int = 5000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int | None = None,
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Compare candidate models using StratifiedKFold CV on training data only.

    The untouched held-out test set is intentionally NOT accepted by this
    function, guaranteeing that model selection cannot use test-set scores.

    Scikit-learn's `cross_validate` clones the full `Pipeline` (TF-IDF
    vectorizer, numerical feature extractor, scaler, and classifier) and fits
    it strictly inside each training fold to prevent data leakage.

    The best model is selected using the highest mean cross-validation F1-score
    (tie-broken by mean CV recall, then mean CV accuracy).
    """
    _validate_cv_splits(y_train, cv_splits)
    resolved_min_df = _resolve_min_df(len(X_train), min_df)

    cv = StratifiedKFold(
        n_splits=cv_splits,
        shuffle=True,
        random_state=random_state,
    )
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, pos_label=1, zero_division=0),
        "recall": make_scorer(recall_score, pos_label=1, zero_division=0),
        "f1_score": make_scorer(f1_score, pos_label=1, zero_division=0),
    }

    candidates = get_candidate_models(random_state=random_state)
    cv_results: dict[str, dict[str, Any]] = {}

    for name, classifier in candidates.items():
        pipeline = build_model_pipeline(
            classifier=classifier,
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=resolved_min_df,
        )
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            error_score="raise",
        )

        val_mean = {
            metric: float(np.mean(scores[f"test_{metric}"]))
            for metric in CV_METRIC_KEYS
        }
        val_std = {
            metric: float(np.std(scores[f"test_{metric}"]))
            for metric in CV_METRIC_KEYS
        }
        val_folds = {
            metric: [float(v) for v in scores[f"test_{metric}"]]
            for metric in CV_METRIC_KEYS
        }
        train_mean = {
            metric: float(np.mean(scores[f"train_{metric}"]))
            for metric in CV_METRIC_KEYS
        }
        train_std = {
            metric: float(np.std(scores[f"train_{metric}"]))
            for metric in CV_METRIC_KEYS
        }

        cv_results[name] = {
            "cv_folds": int(cv_splits),
            "validation": {
                "mean": val_mean,
                "std": val_std,
                "fold_scores": val_folds,
            },
            "train": {
                "mean": train_mean,
                "std": train_std,
            },
        }

    best_model_name = max(
        cv_results.keys(),
        key=lambda model_name: (
            cv_results[model_name]["validation"]["mean"]["f1_score"],
            cv_results[model_name]["validation"]["mean"]["recall"],
            cv_results[model_name]["validation"]["mean"]["accuracy"],
        ),
    )

    return best_model_name, cv_results


def fit_and_evaluate_best_model(
    best_model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    random_state: int = DEFAULT_RANDOM_STATE,
    max_features: int = 5000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int | None = None,
) -> tuple[Pipeline, dict[str, Any]]:
    """Refit the CV-selected model on full training data and evaluate once on test.

    Also records metrics on the full training set so overfitting can be checked
    while keeping training and test results clearly separated.
    """
    candidates = get_candidate_models(random_state=random_state)
    if best_model_name not in candidates:
        raise ValueError(
            f"Unknown model name: {best_model_name!r}. "
            f"Available models: {list(candidates.keys())}"
        )

    resolved_min_df = _resolve_min_df(len(X_train), min_df)
    best_pipeline = build_model_pipeline(
        classifier=candidates[best_model_name],
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=resolved_min_df,
    )
    best_pipeline.fit(X_train, y_train)

    # Evaluate training set (for overfitting visibility) and held-out test set ONCE.
    train_eval = evaluate_model(best_pipeline, X_train, y_train)
    test_eval = evaluate_model(best_pipeline, X_test, y_test)

    return best_pipeline, {
        "train": train_eval,
        "test": test_eval,
    }


def train_and_compare_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv_splits: int = DEFAULT_CV_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
    max_features: int = 5000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int | None = None,
) -> tuple[str, Pipeline, dict[str, dict[str, Any]], dict[str, Any]]:
    """Run leak-free CV selection on training data, then evaluate the winner once.

    Returns:
        `(best_model_name, best_pipeline, cv_results, final_evaluation)`
    """
    best_model_name, cv_results = cross_validate_models(
        X_train=X_train,
        y_train=y_train,
        cv_splits=cv_splits,
        random_state=random_state,
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
    )
    best_pipeline, final_evaluation = fit_and_evaluate_best_model(
        best_model_name=best_model_name,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        random_state=random_state,
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
    )
    return best_model_name, best_pipeline, cv_results, final_evaluation


def save_model(
    pipeline: Pipeline,
    path: str | Path = DEFAULT_MODEL_PATH,
    metadata: dict[str, Any] | None = None,
    metadata_path: str | Path | None = DEFAULT_METADATA_PATH,
) -> Path:
    """Persist a trained Pipeline with joblib and optionally save JSON metadata."""
    model_path = Path(path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    if metadata is not None and metadata_path is not None:
        meta_file = Path(metadata_path)
        meta_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            **metadata,
        }
        meta_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return model_path


def load_model(path: str | Path = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load a persisted SafeMail Pipeline from disk."""
    model_path = Path(path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. "
            "Run 'python train.py --data data\\your_dataset.csv' first."
        )
    return joblib.load(model_path)


def predict_email(pipeline: Pipeline, email_text: str) -> dict[str, Any]:
    """Classify a single email and return prediction, scores, and indicators."""
    cleaned = validate_email_input(email_text)
    input_df = pd.DataFrame({TEXT_COLUMN: [cleaned]})

    prediction = int(pipeline.predict(input_df)[0])
    if not hasattr(pipeline, "predict_proba"):
        raise ValueError("The loaded model does not support probability estimates.")

    probabilities = pipeline.predict_proba(input_df)[0]
    classes = list(pipeline.classes_)
    prob_map = {int(cls): float(prob) for cls, prob in zip(classes, probabilities)}

    safe_prob = prob_map.get(0, 0.0)
    phishing_prob = prob_map.get(1, 0.0)
    confidence = phishing_prob if prediction == 1 else safe_prob

    return {
        "prediction": prediction,
        "label": LABEL_NAMES.get(prediction, str(prediction)),
        "safe_probability": safe_prob,
        "phishing_probability": phishing_prob,
        "confidence": confidence,
        "features": extract_features_from_text(cleaned),
        "indicators": extract_warning_indicators(cleaned),
    }
