# SafeMail – Phishing Email Detection Model

SafeMail is a beginner-friendly, modular Python machine learning project that classifies emails as **Phishing** or **Safe** using Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn, and Streamlit.

It combines **TF-IDF text features** with **handcrafted numerical email features** inside a single leak-free Scikit-learn `Pipeline` / `ColumnTransformer`, compares multiple classifiers on a stratified train/test split, and presents predictions and evaluation reports in an interactive Streamlit web app.

> **Disclaimer:** SafeMail is an educational internship project. Confidence scores are statistical probability estimates produced by a machine learning model—they are **not** a guarantee that an email is safe or malicious.

---

## Project Structure

```text
safemail/
├── app.py                     # Streamlit web interface (Scanner + Evaluation)
├── train.py                   # CLI script to train, compare, evaluate & save model
├── requirements.txt           # Python dependencies
├── README.md                  # Project overview & setup instructions
├── .gitignore                 # Excludes datasets, binaries, venvs, reports
├── src/
│   ├── __init__.py
│   ├── preprocessing.py       # Loading, cleaning, label normalization & validation
│   ├── features.py            # TF-IDF + numerical feature extraction pipeline
│   ├── model.py               # Candidate models, split, train/compare, joblib I/O
│   └── evaluation.py          # Metrics, confusion matrix & comparison plots
├── tests/
│   ├── __init__.py
│   ├── test_preprocessing.py  # Preprocessing & validation tests
│   ├── test_features.py       # Feature extraction & pipeline tests
│   └── test_model.py          # Training, persistence, prediction & evaluation tests
├── data/
│   └── README.md              # Public dataset sources & expected CSV format
├── models/                    # Saved trained model (gitignored)
└── reports/                   # Generated metrics & plots (gitignored)
```

---

## Tech Stack

- **Python 3.12**
- **Scikit-learn** (`Pipeline`, `ColumnTransformer`, `TfidfVectorizer`, `MaxAbsScaler`, `LogisticRegression`, `MultinomialNB`, `ComplementNB`)
- **Pandas** & **NumPy**
- **Matplotlib** & **Seaborn**
- **Streamlit**
- **Joblib**
- **Pytest**

---

## Dataset Setup

This repository does **not** include any dataset, trained model binary, or fabricated metrics. Download a publicly available CSV dataset and save it inside `data/`.

Recommended sources (see [`data/README.md`](data/README.md) for full details):
1. [Kaggle – Phishing Email Detection (`subhajournal/phishingemails`)](https://www.kaggle.com/datasets/subhajournal/phishingemails) — columns `Email Text`, `Email Type`
2. [Kaggle – Phishing Email Dataset (`naserabdullahalam/phishing-email-dataset`)](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset) — columns `text_combined`, `label`

---

## Features & ML Design

1. **Preprocessing (`src/preprocessing.py`)**
   - Handles missing values, blank emails, invalid labels, and duplicate records (deduplicated by normalized text to prevent train/test leakage).
   - Preserves raw URLs and HTML links for numerical feature extraction, while normalizing text (lowercasing, URL/email placeholder tokens, HTML stripping, punctuation cleanup) inside the TF-IDF branch.
   - Standardizes labels to `0` (`Safe`) and `1` (`Phishing`).

2. **Feature Extraction (`src/features.py`)**
   - **Text branch:** `TfidfVectorizer` (unigrams + bigrams, English stop words, sublinear TF).
   - **Numerical branch:** `url_count`, `link_count`, `shortened_url_count`, `ip_url_count`, `suspicious_keyword_count`, `email_length`, `word_count`, `exclamation_count`, `digit_ratio`, `uppercase_ratio`, and `special_char_count`.
   - Scaled with `MaxAbsScaler` so all values remain non-negative even for unseen emails (required by `MultinomialNB` and `ComplementNB`).

3. **Model Selection & Anti-Leakage (`src/model.py`)**
   - Creates a reproducible stratified train/test split (`random_state=42`) and sets the test set aside untouched.
   - Compares **Logistic Regression**, **Multinomial Naive Bayes**, and **Complement Naive Bayes** strictly on the **training dataset** using **`StratifiedKFold` cross-validation** (default: 5 folds).
   - Preprocessing (`TfidfVectorizer`), numerical feature extraction (`EmailFeatureExtractor`), and scaling (`MaxAbsScaler`) are wrapped inside a Scikit-learn `Pipeline` and fitted independently inside **each training fold** to prevent data leakage.
   - Selects the best model using the highest **mean cross-validation F1-score** (tie-broken by mean CV recall, then mean CV accuracy)—never using test-set scores.
   - Refits the selected model on the complete training dataset and evaluates it **exactly once** on the untouched test dataset to report final accuracy, precision, recall, F1-score, confusion matrix, and classification report.
   - Clearly separates **CV validation**, **CV training**, **final held-out test**, and **full training** metrics in console output, reports, and the Streamlit UI.

---

## Setup & Usage (PowerShell)

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Run unit tests

Tests run completely in memory without downloading any dataset or retraining a production model:

```powershell
pytest -v
```

### 4. Train and evaluate the model

Place your downloaded CSV in `data\` (for example `data\Phishing_Email.csv`) and run:

```powershell
python train.py --data data\Phishing_Email.csv
```

Optional flags:

```powershell
python train.py --data data\your_file.csv --text-col "Email Text" --label-col "Email Type" --test-size 0.2 --cv-folds 5 --random-state 42 --max-features 5000
```

This creates:
- `models/safemail_model.joblib` and `models/model_metadata.json`
- `reports/evaluation_metrics.json`
- `reports/classification_report.txt`
- `reports/cv_model_comparison.png`
- `reports/confusion_matrix_test.png` and `reports/confusion_matrix_train.png`

### 5. Launch the Streamlit app

```powershell
streamlit run app.py
```

The app provides two pages:
- **Email Scanner:** Paste any email to inspect its predicted label, statistical confidence score (with disclaimer), heuristic warning indicators, and extracted numerical features.
- **Model Evaluation:** View the StratifiedKFold cross-validation comparison (training data only), the selected best model, and its single final held-out test evaluation (accuracy, precision, recall, F1-score, confusion matrix, classification report, and full training set metrics for overfitting checks).

---
## 📸 Application Screenshots

\<p align="center">   \<img src="screenshot/1.png" width="45%" alt="SafeMail Screenshot 1">   \<img src="screenshot/2.png" width="45%" alt="SafeMail Screenshot 2"> \</p>

\<p align="center">   \<img src="screenshot/7.png" width="45%" alt="SafeMail Screenshot 7">   \<img src="screenshot/9.png" width="45%" alt="SafeMail Screenshot 9"> \</p>

\<p align="center">
&#x20; \<img src="screenshot/12.png" width="45%" alt="SafeMail Screenshot 12">
\</p>


## Limitations

- Trained models reflect the style and distribution of the dataset you provide; modern spear-phishing or image-only phishing emails may be missed.
- Heuristic keyword/URL indicators are intended as explanatory aids, not standalone security rules.
- SafeMail does not inspect email headers (SPF/DKIM/DMARC), attachments, or live destination URLs.
