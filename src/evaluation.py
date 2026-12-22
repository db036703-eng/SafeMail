"""Model evaluation metrics, visualizations, and report persistence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

# Use a non-interactive backend so plotting works cleanly on headless/CLI runs.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEFAULT_METRICS_PATH = Path("reports/evaluation_metrics.json")
CLASS_NAMES: tuple[str, str] = ("Safe", "Phishing")


def compute_classification_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    """Compute binary accuracy, precision, recall, and F1-score."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
    }


def evaluate_model(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
) -> dict[str, Any]:
    """Evaluate a fitted pipeline on a dataset split."""
    y_pred = pipeline.predict(X)
    metrics = compute_classification_metrics(y, y_pred)
    cm = confusion_matrix(y, y_pred, labels=[0, 1])

    report_text = classification_report(
        y,
        y_pred,
        labels=[0, 1],
        target_names=list(CLASS_NAMES),
        zero_division=0,
    )
    report_dict = classification_report(
        y,
        y_pred,
        labels=[0, 1],
        target_names=list(CLASS_NAMES),
        zero_division=0,
        output_dict=True,
    )

    return {
        "metrics": metrics,
        "confusion_matrix": cm.tolist(),
        "classification_report_text": report_text,
        "classification_report_dict": report_dict,
    }


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    class_names: tuple[str, str] = CLASS_NAMES,
    title: str = "Confusion Matrix (Test Set)",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Create a confusion matrix heatmap displaying counts and row percentages."""
    matrix = np.asarray(cm, dtype=int)
    row_sums = matrix.sum(axis=1, keepdims=True)
    percentages = np.divide(
        matrix,
        row_sums,
        out=np.zeros_like(matrix, dtype=float),
        where=row_sums != 0,
    ) * 100.0

    annotations = np.asarray(
        [
            [f"{matrix[i, j]}\n({percentages[i, j]:.1f}%)" for j in range(matrix.shape[1])]
            for i in range(matrix.shape[0])
        ]
    )

    fig, ax = plt.subplots(figsize=(6, 4.8))
    sns.heatmap(
        matrix,
        annot=annotations,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=list(class_names),
        yticklabels=list(class_names),
        linewidths=0.5,
        linecolor="#d0d7de",
        ax=ax,
    )
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontsize=10)
    ax.set_ylabel("True Label", fontsize=10)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")

    return fig


def plot_cv_comparison(
    cv_results: dict[str, dict[str, Any]],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot mean StratifiedKFold CV validation metrics (±1 std) on training data."""
    metric_keys = [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1_score", "F1-Score"),
    ]
    model_names = list(cv_results.keys())
    n_models = len(model_names)
    x = np.arange(len(metric_keys))
    bar_width = 0.8 / max(n_models, 1)

    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    for idx, model_name in enumerate(model_names):
        entry = cv_results[model_name]["validation"]
        means = [entry["mean"][key] for key, _ in metric_keys]
        stds = [entry["std"][key] for key, _ in metric_keys]
        offset = (idx - (n_models - 1) / 2.0) * bar_width
        ax.bar(
            x + offset,
            means,
            width=bar_width,
            yerr=stds,
            capsize=3,
            label=model_name,
        )

    cv_folds = cv_results[model_names[0]].get("cv_folds", "?") if model_names else "?"
    ax.set_title(
        f"Cross-Validation Comparison ({cv_folds}-Fold StratifiedKFold, Training Data Only)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metric_keys])
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Mean Score (±1 Std)", fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(title="Classifier", loc="lower right")
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")

    return fig


def plot_model_comparison(
    results: dict[str, dict[str, Any]],
    split: str = "test",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot a grouped bar chart comparing model metrics on a chosen split."""
    if split not in {"train", "test"}:
        raise ValueError(f"split must be 'train' or 'test', got {split!r}.")

    rows = []
    metric_labels = {
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1_score": "F1-Score",
    }
    for model_name, model_data in results.items():
        metrics = model_data[split]["metrics"]
        for key, display_name in metric_labels.items():
            rows.append(
                {
                    "Model": model_name,
                    "Metric": display_name,
                    "Score": metrics[key],
                }
            )

    plot_df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.barplot(data=plot_df, x="Metric", y="Score", hue="Model", ax=ax)

    split_title = "Test Set" if split == "test" else "Training Set"
    ax.set_title(f"Model Comparison ({split_title})", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_xlabel("")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(title="Classifier", loc="lower right")
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")

    return fig


def save_evaluation_artifacts(
    best_model_name: str,
    cv_results: dict[str, dict[str, Any]],
    final_evaluation: dict[str, Any],
    dataset_stats: dict[str, Any],
    split_info: dict[str, Any],
    reports_dir: str | Path = "reports",
) -> dict[str, Path]:
    """Save CV selection results, single final test evaluation, and charts."""
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = out_dir / "evaluation_metrics.json"
    report_txt_path = out_dir / "classification_report.txt"
    cv_comparison_path = out_dir / "cv_model_comparison.png"
    cm_test_path = out_dir / "confusion_matrix_test.png"
    cm_train_path = out_dir / "confusion_matrix_train.png"

    cv_folds = split_info.get("cv_folds", "?")
    selection_criterion = (
        f"Highest mean {cv_folds}-fold StratifiedKFold cross-validation F1-score "
        "on the training dataset (tie-broken by mean CV recall, then mean CV accuracy). "
        "The held-out test set was NOT used for model selection and was evaluated once."
    )

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "best_model": best_model_name,
        "selection_criterion": selection_criterion,
        "dataset_stats": dataset_stats,
        "split_info": split_info,
        "cv_results": cv_results,
        "final_evaluation": final_evaluation,
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "SafeMail – Phishing Email Detection Evaluation Report",
        "=" * 64,
        f"Selected Best Model (via CV F1-score): {best_model_name}",
        f"Generated (UTC): {payload['generated_at_utc']}",
        f"Train samples: {split_info.get('train_rows')} | Test samples: {split_info.get('test_rows')}",
        f"CV folds (StratifiedKFold on train only): {cv_folds}",
        f"Random state: {split_info.get('random_state')} | Test size: {split_info.get('test_size')}",
        "",
        "1. CROSS-VALIDATION RESULTS (TRAINING SET ONLY – MODEL SELECTION)",
        "-" * 64,
    ]
    for model_name, model_cv in cv_results.items():
        marker = " *SELECTED*" if model_name == best_model_name else ""
        lines.append(f"Model: {model_name}{marker}")
        lines.append("  [CV Validation Folds: Mean ± Std]")
        for metric in ("accuracy", "precision", "recall", "f1_score"):
            mean_val = model_cv["validation"]["mean"][metric]
            std_val = model_cv["validation"]["std"][metric]
            lines.append(f"    {metric:10s}: {mean_val:.4f} ± {std_val:.4f}")
        lines.append("  [CV Training Folds: Mean ± Std]")
        for metric in ("accuracy", "precision", "recall", "f1_score"):
            mean_val = model_cv["train"]["mean"][metric]
            std_val = model_cv["train"]["std"][metric]
            lines.append(f"    {metric:10s}: {mean_val:.4f} ± {std_val:.4f}")
        lines.append("")

    lines.extend(
        [
            "2. FINAL HELD-OUT TEST SET EVALUATION (SELECTED MODEL – ONCE)",
            "-" * 64,
            f"Model: {best_model_name}",
        ]
    )
    for metric, value in final_evaluation["test"]["metrics"].items():
        lines.append(f"  {metric:10s}: {value:.4f}")
    lines.append("")
    lines.append("Classification Report (Test Set):")
    lines.append(final_evaluation["test"]["classification_report_text"])
    lines.append(
        "Confusion Matrix (Test Set) [rows=True (Safe, Phishing), cols=Pred]:"
    )
    lines.append(str(final_evaluation["test"]["confusion_matrix"]))
    lines.append("")
    lines.extend(
        [
            "3. FULL TRAINING SET METRICS (SELECTED MODEL – OVERFITTING CHECK)",
            "-" * 64,
        ]
    )
    for metric, value in final_evaluation["train"]["metrics"].items():
        lines.append(f"  {metric:10s}: {value:.4f}")
    lines.append("")
    lines.append("Classification Report (Training Set):")
    lines.append(final_evaluation["train"]["classification_report_text"])

    report_txt_path.write_text("\n".join(lines), encoding="utf-8")

    fig_cv = plot_cv_comparison(cv_results, save_path=cv_comparison_path)
    plt.close(fig_cv)

    fig_test = plot_confusion_matrix(
        final_evaluation["test"]["confusion_matrix"],
        title=f"Confusion Matrix – {best_model_name} (Test Set)",
        save_path=cm_test_path,
    )
    plt.close(fig_test)

    fig_train = plot_confusion_matrix(
        final_evaluation["train"]["confusion_matrix"],
        title=f"Confusion Matrix – {best_model_name} (Full Training Set)",
        save_path=cm_train_path,
    )
    plt.close(fig_train)

    return {
        "metrics_json": metrics_path,
        "report_txt": report_txt_path,
        "cv_model_comparison": cv_comparison_path,
        "confusion_matrix_test": cm_test_path,
        "confusion_matrix_train": cm_train_path,
    }


def load_evaluation_metrics(
    path: str | Path = DEFAULT_METRICS_PATH,
) -> dict[str, Any] | None:
    """Load saved evaluation metrics JSON if available, else return None."""
    metrics_path = Path(path)
    if not metrics_path.exists():
        return None
    try:
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
