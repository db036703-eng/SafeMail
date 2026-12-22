"""Command-line training script for SafeMail – Phishing Email Detection Model.

Workflow:
1. Load, clean, and deduplicate CSV dataset.
2. Create a reproducible stratified train/test split.
3. Compare candidate models strictly on the TRAINING set using StratifiedKFold CV.
   (Preprocessing and feature extraction run inside each fold via Pipeline.)
4. Select the best model using mean cross-validation F1-score.
5. Refit the selected model on the complete training set.
6. Evaluate the selected model EXACTLY ONCE on the untouched test set.
7. Save the trained pipeline (joblib) and evaluation artifacts.

Example usage (PowerShell):
    python train.py --data data\\Phishing_Email.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.evaluation import save_evaluation_artifacts
from src.model import (
    DEFAULT_CV_SPLITS,
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_RANDOM_STATE,
    cross_validate_models,
    fit_and_evaluate_best_model,
    save_model,
    split_dataset,
)
from src.preprocessing import load_dataset, preprocess_dataframe


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for model training."""
    parser = argparse.ArgumentParser(
        description="Select via StratifiedKFold CV, refit, evaluate once, and save SafeMail."
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/phishing_emails.csv",
        help="Path to the CSV email dataset (default: data/phishing_emails.csv).",
    )
    parser.add_argument(
        "--text-col",
        type=str,
        default=None,
        help="Optional explicit email text column name (auto-detected if omitted).",
    )
    parser.add_argument(
        "--label-col",
        type=str,
        default=None,
        help="Optional explicit label column name (auto-detected if omitted).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data reserved for the untouched test set (default: 0.2).",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=DEFAULT_CV_SPLITS,
        help=f"Number of StratifiedKFold CV splits on training data (default: {DEFAULT_CV_SPLITS}).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=DEFAULT_RANDOM_STATE,
        help=f"Random seed for reproducibility (default: {DEFAULT_RANDOM_STATE}).",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=5000,
        help="Maximum number of TF-IDF vocabulary features (default: 5000).",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help=f"Output path for the trained joblib model (default: {DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument(
        "--reports-dir",
        type=str,
        default="reports",
        help="Directory to save evaluation metrics and charts (default: reports).",
    )
    return parser.parse_args(argv)


def print_cv_summary(cv_results: dict, best_model_name: str, cv_folds: int) -> None:
    """Print StratifiedKFold cross-validation metrics (training data only)."""
    header = (
        f"{'Model':<26} {'Fold Split':<11} {'Accuracy':>15} "
        f"{'Precision':>15} {'Recall':>15} {'F1-Score':>15}"
    )
    print("\n" + "=" * len(header))
    print(f"STEP 1: {cv_folds}-FOLD STRATIFIED CV ON TRAINING SET ONLY (MODEL SELECTION)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    def fmt(entry: dict, key: str) -> str:
        return f"{entry['mean'][key]:.4f}±{entry['std'][key]:.4f}"

    for model_name, model_cv in cv_results.items():
        marker = " *" if model_name == best_model_name else ""
        val = model_cv["validation"]
        trn = model_cv["train"]
        print(
            f"{model_name + marker:<26} {'CV-VAL':<11} "
            f"{fmt(val, 'accuracy'):>15} {fmt(val, 'precision'):>15} "
            f"{fmt(val, 'recall'):>15} {fmt(val, 'f1_score'):>15}"
        )
        print(
            f"{'':<26} {'CV-TRAIN':<11} "
            f"{fmt(trn, 'accuracy'):>15} {fmt(trn, 'precision'):>15} "
            f"{fmt(trn, 'recall'):>15} {fmt(trn, 'f1_score'):>15}"
        )
        print("-" * len(header))

    print("* Selected via highest mean CV-VAL F1-score (test set was NOT touched).")


def print_final_evaluation(best_model_name: str, final_evaluation: dict) -> None:
    """Print final held-out test metrics separately from full training metrics."""
    header = (
        f"{'Split':<16} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}"
    )
    print("\n" + "=" * 64)
    print(f"STEP 2: FINAL EVALUATION – {best_model_name}")
    print("=" * 64)
    print(header)
    print("-" * len(header))

    for split_key, split_label in (
        ("test", "TEST (UNTOUCHED)"),
        ("train", "TRAIN (FULL)"),
    ):
        m = final_evaluation[split_key]["metrics"]
        print(
            f"{split_label:<16} {m['accuracy']:>10.4f} {m['precision']:>10.4f} "
            f"{m['recall']:>10.4f} {m['f1_score']:>10.4f}"
        )
    print("-" * len(header))

    test_eval = final_evaluation["test"]
    print("\nClassification Report (Test Set):")
    print(test_eval["classification_report_text"])
    print("Confusion Matrix (Test Set) [rows=True (Safe, Phishing), cols=Pred]:")
    print(test_eval["confusion_matrix"])


def main(argv: list[str] | None = None) -> int:
    """Run the full leak-free SafeMail training and evaluation workflow."""
    args = parse_args(argv)

    if args.max_features < 1:
        print("Error: --max-features must be a positive integer.", file=sys.stderr)
        return 1

    try:
        print(f"Loading dataset from: {args.data}")
        raw_df = load_dataset(
            args.data,
            text_col=args.text_col,
            label_col=args.label_col,
        )

        clean_df, dataset_stats = preprocess_dataframe(
            raw_df,
            text_col=args.text_col,
            label_col=args.label_col,
        )

        print("\nPreprocessing Summary")
        print("-" * 40)
        print(f"Detected text column : {dataset_stats['detected_text_col']}")
        print(f"Detected label column: {dataset_stats['detected_label_col']}")
        print(f"Initial rows         : {dataset_stats['initial_rows']}")
        print(f"Dropped missing text : {dataset_stats['dropped_missing_text']}")
        print(f"Dropped missing label: {dataset_stats['dropped_missing_label']}")
        print(f"Dropped empty text   : {dataset_stats['dropped_empty_text']}")
        print(f"Dropped bad labels   : {dataset_stats['dropped_invalid_labels']}")
        print(f"Dropped duplicates   : {dataset_stats['dropped_duplicates']}")
        print(f"Final clean rows     : {dataset_stats['final_rows']}")
        print(f"Class counts         : {dataset_stats['class_counts']}")

        X_train, X_test, y_train, y_test = split_dataset(
            clean_df,
            test_size=args.test_size,
            random_state=args.random_state,
        )

        split_info = {
            "dataset_file": str(Path(args.data).name),
            "test_size": args.test_size,
            "cv_folds": args.cv_folds,
            "random_state": args.random_state,
            "max_features": args.max_features,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_class_counts": {
                "Safe": int((y_train == 0).sum()),
                "Phishing": int((y_train == 1).sum()),
            },
            "test_class_counts": {
                "Safe": int((y_test == 0).sum()),
                "Phishing": int((y_test == 1).sum()),
            },
        }

        print(
            f"\nSplit complete: {split_info['train_rows']} training rows, "
            f"{split_info['test_rows']} untouched test rows "
            f"(stratified, seed={args.random_state})."
        )
        print(
            f"Running {args.cv_folds}-fold StratifiedKFold CV on training data "
            "(fitting TF-IDF & scaler inside each fold)..."
        )

        # Model selection uses ONLY training data — test set is untouched.
        best_model_name, cv_results = cross_validate_models(
            X_train=X_train,
            y_train=y_train,
            cv_splits=args.cv_folds,
            random_state=args.random_state,
            max_features=args.max_features,
        )
        print_cv_summary(cv_results, best_model_name, args.cv_folds)

        # Refit ONLY the selected model on full training data and evaluate once on test.
        print(
            f"\nRefitting '{best_model_name}' on full training set and evaluating "
            "once on the untouched test set..."
        )
        best_pipeline, final_evaluation = fit_and_evaluate_best_model(
            best_model_name=best_model_name,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            random_state=args.random_state,
            max_features=args.max_features,
        )
        print_final_evaluation(best_model_name, final_evaluation)

        model_path = save_model(
            best_pipeline,
            path=args.model_path,
            metadata={
                "best_model": best_model_name,
                "selection_method": f"{args.cv_folds}-fold StratifiedKFold CV mean F1-score (train only)",
                "dataset_stats": dataset_stats,
                "split_info": split_info,
                "cv_validation_mean_metrics": cv_results[best_model_name]["validation"]["mean"],
                "test_metrics": final_evaluation["test"]["metrics"],
            },
            metadata_path=DEFAULT_METADATA_PATH
            if Path(args.model_path) == DEFAULT_MODEL_PATH
            else Path(args.model_path).with_suffix(".metadata.json"),
        )
        artifacts = save_evaluation_artifacts(
            best_model_name=best_model_name,
            cv_results=cv_results,
            final_evaluation=final_evaluation,
            dataset_stats=dataset_stats,
            split_info=split_info,
            reports_dir=args.reports_dir,
        )

        print(f"\nSaved trained model to: {model_path}")
        print("Saved evaluation artifacts:")
        for artifact_name, artifact_path in artifacts.items():
            print(f"  - {artifact_name}: {artifact_path}")
        return 0

    except (FileNotFoundError, ValueError) as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # pragma: no cover - safety net for CLI UX
        print(f"\nUnexpected error during training: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
