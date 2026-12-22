"""Unit tests for CV model selection, refitting, persistence, prediction, and evaluation."""

from __future__ import annotations

import inspect
from unittest.mock import patch

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.evaluation import (
    compute_classification_metrics,
    evaluate_model,
    load_evaluation_metrics,
    plot_confusion_matrix,
    plot_cv_comparison,
    save_evaluation_artifacts,
)
from src.model import (
    cross_validate_models,
    fit_and_evaluate_best_model,
    get_candidate_models,
    load_model,
    predict_email,
    save_model,
    split_dataset,
    train_and_compare_models,
)
from src.preprocessing import LABEL_COLUMN, TEXT_COLUMN


@pytest.fixture
def tiny_email_df() -> pd.DataFrame:
    """Small in-memory dataset solely for unit-testing pipeline behavior."""
    phishing = [
        "Urgent! Verify your bank account suspended at http://192.168.1.1/login",
        "Security alert: reset your password immediately https://bit.ly/reset1",
        "Act now to claim your prize winner click here $1000 gift card",
        "Unusual activity detected confirm your identity and OTP immediately",
        "Your account is locked update your payment credit card http://bad.test/pay",
        "Urgent wire transfer invoice due today click here https://tinyurl.com/inv",
        "Password will expire today log in at http://10.0.0.5/verify",
        "Unauthorized login attempt verify your social security number SSN now",
        "Limited time offer claim your prize winner wire transfer $5000",
        "Bank alert: your account suspended reset your password click here",
    ]
    safe = [
        "Hi team, here are the notes from our Monday sprint planning meeting.",
        "Can we reschedule our project review call to Thursday afternoon?",
        "Attached is the quarterly design draft for your feedback.",
        "Thanks for sending over the conference schedule for next month.",
        "Reminder: office lunch starts at 12:30 PM in the main cafeteria.",
        "Please find the Python workshop slides linked in our shared folder.",
        "Let me know when you finish reviewing the pull request documentation.",
        "Wishing everyone a relaxing weekend and safe travels home.",
        "Our study group will meet in the library room 204 after class.",
        "Thank you for your application. We look forward to speaking next week.",
    ]
    return pd.DataFrame(
        {
            TEXT_COLUMN: phishing + safe,
            LABEL_COLUMN: [1] * len(phishing) + [0] * len(safe),
        }
    )


def test_get_candidate_models_has_required_classifiers() -> None:
    models = get_candidate_models(random_state=42)
    assert len(models) >= 3
    assert "Logistic Regression" in models
    assert "Multinomial Naive Bayes" in models
    assert "Complement Naive Bayes" in models


def test_split_dataset_is_stratified_and_reproducible(tiny_email_df: pd.DataFrame) -> None:
    X_tr1, X_te1, y_tr1, y_te1 = split_dataset(tiny_email_df, test_size=0.3, random_state=42)
    X_tr2, X_te2, y_tr2, y_te2 = split_dataset(tiny_email_df, test_size=0.3, random_state=42)

    assert X_tr1.index.tolist() == X_tr2.index.tolist()
    assert X_te1.index.tolist() == X_te2.index.tolist()
    assert y_te1.value_counts().to_dict() == {0: 3, 1: 3}
    assert list(X_tr1.columns) == [TEXT_COLUMN]


def test_split_dataset_rejects_invalid_inputs(tiny_email_df: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        split_dataset(tiny_email_df, test_size=1.5)

    too_small = pd.DataFrame({TEXT_COLUMN: ["a", "b"], LABEL_COLUMN: [0, 1]})
    with pytest.raises(ValueError, match="at least 2 samples"):
        split_dataset(too_small, test_size=0.5)


def test_cross_validate_models_never_accepts_test_data() -> None:
    params = inspect.signature(cross_validate_models).parameters
    assert "X_test" not in params
    assert "y_test" not in params


def test_cross_validate_models_selects_by_mean_cv_f1_and_validates_splits(
    tiny_email_df: pd.DataFrame,
) -> None:
    X_train, _, y_train, _ = split_dataset(tiny_email_df, test_size=0.3, random_state=42)

    with pytest.raises(ValueError, match="at least 2"):
        cross_validate_models(X_train, y_train, cv_splits=1)

    with pytest.raises(ValueError, match="at least 10 samples"):
        cross_validate_models(X_train, y_train, cv_splits=10)

    best_name, cv_results = cross_validate_models(
        X_train, y_train, cv_splits=5, random_state=42, max_features=300
    )
    assert set(cv_results.keys()) == {
        "Logistic Regression",
        "Multinomial Naive Bayes",
        "Complement Naive Bayes",
    }

    for model_cv in cv_results.values():
        assert model_cv["cv_folds"] == 5
        assert len(model_cv["validation"]["fold_scores"]["f1_score"]) == 5
        assert 0.0 <= model_cv["validation"]["mean"]["f1_score"] <= 1.0
        assert 0.0 <= model_cv["train"]["mean"]["f1_score"] <= 1.0

    expected_best = max(
        cv_results.keys(),
        key=lambda name: (
            cv_results[name]["validation"]["mean"]["f1_score"],
            cv_results[name]["validation"]["mean"]["recall"],
            cv_results[name]["validation"]["mean"]["accuracy"],
        ),
    )
    assert best_name == expected_best


def test_model_selection_is_invariant_to_test_labels(
    tiny_email_df: pd.DataFrame,
) -> None:
    """Inverting test labels must not alter the CV-selected model or CV scores."""
    X_train, X_test, y_train, y_test = split_dataset(
        tiny_email_df, test_size=0.3, random_state=42
    )
    y_test_inverted = 1 - y_test

    best_orig, _, cv_orig, eval_orig = train_and_compare_models(
        X_train,
        y_train,
        X_test,
        y_test,
        cv_splits=5,
        random_state=42,
        max_features=300,
    )
    best_flip, _, cv_flip, eval_flip = train_and_compare_models(
        X_train,
        y_train,
        X_test,
        y_test_inverted,
        cv_splits=5,
        random_state=42,
        max_features=300,
    )

    assert best_orig == best_flip
    assert cv_orig == cv_flip
    # Final test evaluation reflects the real (vs. inverted) test labels.
    assert (
        eval_orig["test"]["metrics"]["accuracy"]
        != eval_flip["test"]["metrics"]["accuracy"]
    )


def test_test_set_is_evaluated_exactly_once(tiny_email_df: pd.DataFrame) -> None:
    X_train, X_test, y_train, y_test = split_dataset(
        tiny_email_df, test_size=0.3, random_state=42
    )
    calls: list[pd.DataFrame] = []

    def spy_evaluate(pipeline, X, y):
        calls.append(X)
        return evaluate_model(pipeline, X, y)

    with patch("src.model.evaluate_model", side_effect=spy_evaluate):
        train_and_compare_models(
            X_train,
            y_train,
            X_test,
            y_test,
            cv_splits=3,
            random_state=42,
            max_features=200,
        )

    test_calls = [df for df in calls if df is X_test]
    train_calls = [df for df in calls if df is X_train]
    assert len(test_calls) == 1
    assert len(train_calls) == 1


def test_test_only_vocabulary_does_not_leak_into_fitted_pipeline(
    tiny_email_df: pd.DataFrame,
) -> None:
    X_train, X_test, y_train, y_test = split_dataset(
        tiny_email_df, test_size=0.3, random_state=42
    )
    secret_token = "zzqxunseentesttoken999"
    X_test_marked = X_test.copy()
    X_test_marked.iloc[0, 0] = f"{X_test_marked.iloc[0, 0]} {secret_token}"

    best_name, _ = cross_validate_models(
        X_train, y_train, cv_splits=3, random_state=42, max_features=300
    )
    pipeline, _ = fit_and_evaluate_best_model(
        best_name,
        X_train,
        y_train,
        X_test_marked,
        y_test,
        random_state=42,
        max_features=300,
    )
    tfidf = pipeline.named_steps["features"].named_transformers_["tfidf"]
    assert secret_token not in tfidf.vocabulary_


def test_train_save_load_and_predict_round_trip(
    tiny_email_df: pd.DataFrame, tmp_path
) -> None:
    X_train, X_test, y_train, y_test = split_dataset(
        tiny_email_df, test_size=0.3, random_state=42
    )
    best_name, best_pipeline, cv_results, final_eval = train_and_compare_models(
        X_train,
        y_train,
        X_test,
        y_test,
        cv_splits=5,
        random_state=42,
        max_features=300,
    )

    assert best_name in cv_results
    assert "train" in final_eval
    assert "test" in final_eval
    for metric_value in final_eval["test"]["metrics"].values():
        assert 0.0 <= metric_value <= 1.0

    model_file = tmp_path / "safemail_test.joblib"
    meta_file = tmp_path / "safemail_meta.json"
    save_model(
        best_pipeline,
        path=model_file,
        metadata={"best_model": best_name},
        metadata_path=meta_file,
    )
    assert model_file.exists()
    assert meta_file.exists()

    reloaded = load_model(model_file)
    sample = "URGENT! Verify your bank password at http://192.168.1.9/login"
    pred_before = predict_email(best_pipeline, sample)
    pred_after = predict_email(reloaded, sample)

    assert pred_before["prediction"] == pred_after["prediction"]
    assert pred_after["label"] in {"Safe", "Phishing"}
    assert abs(
        (pred_after["safe_probability"] + pred_after["phishing_probability"]) - 1.0
    ) < 1e-6
    assert pred_after["confidence"] == pytest.approx(
        max(pred_after["safe_probability"], pred_after["phishing_probability"])
    )
    assert "features" in pred_after
    assert "indicators" in pred_after

    with pytest.raises(ValueError):
        predict_email(reloaded, "   ")

    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.joblib")


def test_evaluation_metrics_plots_and_artifacts(
    tiny_email_df: pd.DataFrame, tmp_path
) -> None:
    metrics = compute_classification_metrics([0, 0, 1, 1], [0, 1, 1, 1])
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["precision"] == pytest.approx(2 / 3)

    X_train, X_test, y_train, y_test = split_dataset(
        tiny_email_df, test_size=0.3, random_state=42
    )
    best_name, _, cv_results, final_eval = train_and_compare_models(
        X_train,
        y_train,
        X_test,
        y_test,
        cv_splits=5,
        random_state=42,
        max_features=200,
    )

    fig_cm = plot_confusion_matrix(final_eval["test"]["confusion_matrix"])
    plt.close(fig_cm)

    fig_cv = plot_cv_comparison(cv_results)
    plt.close(fig_cv)

    artifacts = save_evaluation_artifacts(
        best_model_name=best_name,
        cv_results=cv_results,
        final_evaluation=final_eval,
        dataset_stats={"final_rows": len(tiny_email_df), "dropped_duplicates": 0},
        split_info={
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "cv_folds": 5,
            "random_state": 42,
        },
        reports_dir=tmp_path / "reports",
    )
    for path in artifacts.values():
        assert path.exists()

    loaded = load_evaluation_metrics(artifacts["metrics_json"])
    assert loaded is not None
    assert loaded["best_model"] == best_name
    assert "cv_results" in loaded
    assert "final_evaluation" in loaded
    assert load_evaluation_metrics(tmp_path / "missing.json") is None
