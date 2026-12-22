# Dataset Guide

SafeMail does **not** bundle any dataset in this repository. Download a publicly available phishing and legitimate email CSV dataset and place it inside this `data/` directory before running `train.py`.

## Recommended Public Datasets

1. **Kaggle – Phishing Email Detection (`subhajournal/phishingemails`)**
   - URL: https://www.kaggle.com/datasets/subhajournal/phishingemails
   - Typical filename: `Phishing_Email.csv`
   - Columns:
     - `Email Text`: raw email body text
     - `Email Type`: `"Phishing Email"` or `"Safe Email"`

2. **Kaggle – Phishing Email Dataset (`naserabdullahalam/phishing-email-dataset`)**
   - URL: https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset
   - Typical filename: `phishing_email.csv`
   - Aggregates public email corpora (such as Enron, Ling, CEAS, Nazario, Nigerian Fraud, and SpamAssassin).
   - Columns:
     - `text_combined`: combined email subject and body text
     - `label`: `0` (legitimate/safe) or `1` (phishing)

## Expected CSV Format

SafeMail accepts any UTF-8 (or Latin-1 fallback) CSV containing:
- One **email text** column (auto-detected names include `text`, `Email Text`, `email_text`, `text_combined`, `body`, `message`, `content`, `email`)
- One **label** column (auto-detected names include `label`, `Email Type`, `email_type`, `class`, `target`, `spam`, `is_phishing`, `category`)

Supported label values (case-insensitive):
- **Safe (`0`)**: `0`, `safe`, `safe email`, `legitimate`, `ham`, `benign`, `not phishing`, `normal`
- **Phishing (`1`)**: `1`, `phishing`, `phishing email`, `spam`, `malicious`, `scam`, `fraud`

If your CSV uses different column names, pass them explicitly to `train.py`:

```powershell
python train.py --data data\your_dataset.csv --text-col body_col --label-col target_col
```

> **Note:** All `data/*.csv` files are excluded from Git by `.gitignore` to keep the repository lightweight and avoid redistributing third-party datasets.
