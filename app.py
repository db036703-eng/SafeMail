"""Streamlit web application for SafeMail – Phishing Email Detection Model."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.evaluation import DEFAULT_METRICS_PATH, load_evaluation_metrics
from src.model import DEFAULT_MODEL_PATH, load_model, predict_email

REPORTS_DIR = Path("reports")

# Illustrative sample texts only populate the input box.
# They are always evaluated dynamically by the trained model—never hardcoded.
SAMPLE_PHISHING_EMAIL = (
    "URGENT SECURITY ALERT!!!\n\n"
    "Your bank account has been suspended due to unusual activity.\n"
    "Click here immediately to verify your account and reset your password:\n"
    "http://192.168.10.25/login?verify=true\n"
    "Or use our backup link: https://bit.ly/3fake-reset\n\n"
    "Failure to act now within 24 hours will result in your account being locked. "
    "Confirm your credit card and OTP code to restore access."
)

SAMPLE_SAFE_EMAIL = (
    "Hi team,\n\n"
    "Here are the notes from this morning's weekly project sync.\n"
    "Please review the sprint tasks before Thursday afternoon and leave any "
    "comments directly in our shared document.\n\n"
    "Best regards,\n"
    "Alex"
)

FEATURE_LABELS: dict[str, str] = {
    "url_count": "Raw URL Count (http / https / www)",
    "link_count": "HTML / Markdown Hyperlink Count",
    "shortened_url_count": "Shortened URL Count",
    "ip_url_count": "Raw IP-Address URL Count",
    "suspicious_keyword_count": "Suspicious Keyword Count",
    "email_length": "Email Length (characters)",
    "word_count": "Word Count",
    "exclamation_count": "Exclamation Mark Count (!)",
    "digit_ratio": "Digit Ratio",
    "uppercase_ratio": "Uppercase Letter Ratio",
    "special_char_count": "Special Symbol Count ($, €, £, %, @, #)",
}


@st.cache_resource
def get_cached_model(model_path_str: str, modified_time: float):
    """Load and cache the trained joblib model, refreshing if the file changes."""
    return load_model(model_path_str)


def load_trained_pipeline():
    """Return the loaded pipeline or `(None, error_message)` if unavailable."""
    model_path = Path(DEFAULT_MODEL_PATH)
    if not model_path.exists():
        return None, (
            f"No trained model found at `{model_path}`. "
            "Train a model first using:\n\n"
            "```powershell\n"
            "python train.py --data data\\your_dataset.csv\n"
            "```"
        )
    try:
        pipeline = get_cached_model(str(model_path), model_path.stat().st_mtime)
        return pipeline, None
    except Exception as exc:
        return None, f"Failed to load model from `{model_path}`: {exc}"


def render_scanner_page() -> None:
    """Render the interactive email phishing classification page."""
    st.title("SafeMail – Phishing Email Scanner")
    st.caption(
        "Paste an email below to classify it as **Phishing** or **Safe** using a "
        "Scikit-learn TF-IDF + numerical feature pipeline."
    )

    pipeline, load_error = load_trained_pipeline()
    if load_error:
        st.warning(load_error)

    if "email_input" not in st.session_state:
        st.session_state["email_input"] = ""

    col_sample_1, col_sample_2, col_clear = st.columns([1, 1, 1])
    with col_sample_1:
        if st.button("Load Sample Phishing Email", use_container_width=True):
            st.session_state["email_input"] = SAMPLE_PHISHING_EMAIL
    with col_sample_2:
        if st.button("Load Sample Safe Email", use_container_width=True):
            st.session_state["email_input"] = SAMPLE_SAFE_EMAIL
    with col_clear:
        if st.button("Clear Text", use_container_width=True):
            st.session_state["email_input"] = ""

    email_text = st.text_area(
        "Email content",
        key="email_input",
        height=230,
        placeholder="Paste the email subject and body here...",
    )

    analyze_clicked = st.button("Analyze Email", type="primary")
    if not analyze_clicked:
        return

    if pipeline is None:
        st.error("Cannot analyze email until a trained model is saved in `models/`.")
        return

    try:
        result = predict_email(pipeline, email_text)
    except ValueError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"An error occurred while analyzing the email: {exc}")
        return

    st.divider()
    label = result["label"]
    confidence = result["confidence"]
    phishing_prob = result["phishing_probability"]
    safe_prob = result["safe_probability"]

    if label == "Phishing":
        st.error(f"### Prediction: Phishing ({confidence * 100:.1f}% model score)")
    else:
        st.success(f"### Prediction: Safe ({confidence * 100:.1f}% model score)")

    m1, m2, m3 = st.columns(3)
    m1.metric("Confidence (Predicted Class)", f"{confidence * 100:.1f}%")
    m2.metric("Phishing Score", f"{phishing_prob * 100:.1f}%")
    m3.metric("Safe Score", f"{safe_prob * 100:.1f}%")

    st.progress(min(max(confidence, 0.0), 1.0))
    st.info(
        "**About this score:** The confidence score is a statistical probability "
        "estimate produced by the machine learning model based on patterns in the "
        "training data. It is **not a guarantee** that an email is safe or malicious. "
        "Always verify unexpected senders, links, attachments, and requests independently."
    )

    st.subheader("Warning Indicators")
    indicators = result["indicators"]
    if indicators["warnings"]:
        for warning in indicators["warnings"]:
            st.warning(warning)
    else:
        st.write("No common heuristic phishing warning indicators were triggered.")

    if indicators["urls"]:
        with st.expander(f"Detected URLs ({len(indicators['urls'])})"):
            for url in indicators["urls"]:
                st.code(url, language=None)

    if indicators["html_links"]:
        with st.expander(
            f"Detected HTML / Markdown Links ({len(indicators['html_links'])})"
        ):
            for link in indicators["html_links"]:
                st.code(link, language=None)

    if indicators["suspicious_keywords"]:
        with st.expander(
            f"Matched Suspicious Keywords ({len(indicators['suspicious_keywords'])})"
        ):
            st.write(", ".join(f"`{kw}`" for kw in indicators["suspicious_keywords"]))

    st.subheader("Extracted Numerical Features")
    features_df = pd.DataFrame(
        [
            {
                "Feature": FEATURE_LABELS.get(key, key),
                "Key": key,
                "Value": value,
            }
            for key, value in result["features"].items()
        ]
    )
    st.dataframe(features_df, hide_index=True, use_container_width=True)


def render_evaluation_page() -> None:
    """Render CV selection results and final held-out test evaluation."""
    st.title("Model Evaluation")
    st.caption(
        "Models are compared and selected using **StratifiedKFold cross-validation "
        "on the training set only**. The selected model is then refitted on the full "
        "training set and evaluated **once** on the untouched test set."
    )

    data = load_evaluation_metrics(DEFAULT_METRICS_PATH)
    if data is None or "cv_results" not in data or "final_evaluation" not in data:
        st.info(
            "No up-to-date evaluation report found yet. Run the training script on a "
            "real CSV dataset to generate cross-validation and held-out test results:\n\n"
            "```powershell\n"
            "python train.py --data data\\your_dataset.csv\n"
            "```"
        )
        return

    best_model = data["best_model"]
    cv_results = data["cv_results"]
    final_evaluation = data["final_evaluation"]
    split_info = data.get("split_info", {})
    dataset_stats = data.get("dataset_stats", {})

    st.success(f"**Selected Best Model:** {best_model}")
    st.caption(data.get("selection_criterion", ""))

    # Prominent Held-Out Test Set Metrics (evaluated ONCE).
    st.subheader(f"Final Test Set Performance – {best_model}")
    best_test_metrics = final_evaluation["test"]["metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{best_test_metrics['accuracy']:.4f}")
    c2.metric("Precision", f"{best_test_metrics['precision']:.4f}")
    c3.metric("Recall", f"{best_test_metrics['recall']:.4f}")
    c4.metric("F1-Score", f"{best_test_metrics['f1_score']:.4f}")

    # Dataset & split transparency.
    with st.expander("Dataset & Split Summary"):
        st.write(f"- **Dataset file:** `{split_info.get('dataset_file', 'N/A')}`")
        st.write(f"- **Final cleaned rows:** {dataset_stats.get('final_rows', 'N/A')}")
        st.write(
            f"- **Dropped duplicates:** {dataset_stats.get('dropped_duplicates', 'N/A')}"
        )
        st.write(
            f"- **Train / Test rows:** {split_info.get('train_rows', 'N/A')} / "
            f"{split_info.get('test_rows', 'N/A')}"
        )
        st.write(
            f"- **CV folds (training data only):** `{split_info.get('cv_folds', 'N/A')}`"
        )
        st.write(f"- **Random state:** `{split_info.get('random_state', 'N/A')}`")
        st.write(f"- **Generated (UTC):** `{data.get('generated_at_utc', 'N/A')}`")

    # Cross-Validation Comparison Table (Training Data Only).
    st.subheader("Step 1: Cross-Validation Comparison (Training Data Only)")
    cv_rows = []
    for model_name, model_cv in cv_results.items():
        for split_key, split_label in (
            ("validation", "CV Validation"),
            ("train", "CV Train"),
        ):
            entry = model_cv[split_key]
            cv_rows.append(
                {
                    "Model": model_name,
                    "Fold Split": split_label,
                    "Accuracy": f"{entry['mean']['accuracy']:.4f} ± {entry['std']['accuracy']:.4f}",
                    "Precision": f"{entry['mean']['precision']:.4f} ± {entry['std']['precision']:.4f}",
                    "Recall": f"{entry['mean']['recall']:.4f} ± {entry['std']['recall']:.4f}",
                    "F1-Score": f"{entry['mean']['f1_score']:.4f} ± {entry['std']['f1_score']:.4f}",
                }
            )
    st.dataframe(pd.DataFrame(cv_rows), hide_index=True, use_container_width=True)

    cv_comparison_img = REPORTS_DIR / "cv_model_comparison.png"
    if cv_comparison_img.exists():
        st.image(
            str(cv_comparison_img),
            caption="Cross-Validation Model Comparison (Training Data Only, Mean ± Std)",
        )

    # Final Selected Model: Test vs. Full Training Set.
    st.subheader(f"Step 2: Final Held-Out Test vs. Full Training Metrics – {best_model}")
    final_rows = []
    for split_key, split_label in (
        ("test", "Test (Untouched, Evaluated Once)"),
        ("train", "Full Training Set (Overfitting Check)"),
    ):
        m = final_evaluation[split_key]["metrics"]
        final_rows.append(
            {
                "Split": split_label,
                "Accuracy": round(m["accuracy"], 4),
                "Precision": round(m["precision"], 4),
                "Recall": round(m["recall"], 4),
                "F1-Score": round(m["f1_score"], 4),
            }
        )
    st.dataframe(pd.DataFrame(final_rows), hide_index=True, use_container_width=True)

    # Confusion Matrix.
    st.subheader(f"Confusion Matrix – {best_model}")
    cm_test_img = REPORTS_DIR / "confusion_matrix_test.png"
    if cm_test_img.exists():
        st.image(str(cm_test_img), caption="Confusion Matrix (Held-Out Test Set)")
    else:
        st.write(final_evaluation["test"]["confusion_matrix"])

    cm_train_img = REPORTS_DIR / "confusion_matrix_train.png"
    if cm_train_img.exists():
        with st.expander("View Full Training Set Confusion Matrix (Overfitting Check)"):
            st.image(str(cm_train_img), caption="Confusion Matrix (Full Training Set)")

    # Classification Reports.
    st.subheader(f"Classification Report – {best_model} (Held-Out Test Set)")
    st.code(final_evaluation["test"]["classification_report_text"], language=None)

    with st.expander("View Full Training Set Classification Report"):
        st.code(
            final_evaluation["train"]["classification_report_text"],
            language=None,
        )


def main() -> None:
    st.set_page_config(
        page_title="SafeMail – Phishing Email Detection",
        page_icon="🛡️",
        layout="centered",
    )

    st.sidebar.title("SafeMail")
    st.sidebar.write("Phishing Email Detection Model")
    page = st.sidebar.radio(
        "Navigation",
        options=("Email Scanner", "Model Evaluation"),
    )
    st.sidebar.divider()
    st.sidebar.caption(
        "Educational internship project. Predictions are probabilistic and do not "
        "guarantee email safety."
    )

    if page == "Email Scanner":
        render_scanner_page()
    else:
        render_evaluation_page()


if __name__ == "__main__":
    main()
