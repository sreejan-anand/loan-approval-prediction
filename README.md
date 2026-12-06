# Loan Approval Prediction — Vermont HMDA 2024

Teacher-ready classroom project by Sreejan Anand. Open this AIML folder in VS Code. It contains the supplied PDF and presentation, the complete public CSV, runnable Python, and results/reference material.

## Quick start

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python src/train_model.py

The raw CSV is already included. To refresh it, append --download to the training command. Example prediction after training:

    python src/predict.py --annual-income 85000 --loan-amount 245000 --dti 33

Prediction command amounts are in dollars; the training features are stored in thousands of dollars. DTI is a percentage number.

## What it predicts

The model estimates a historical HMDA action: Approved (codes 1 and 2) or Denied (code 3), using income, loan amount, and debt-to-income ratio. Positive class is Denied. It does not predict repayment or default and is not suitable for real lending decisions.

## Where to find things

- Code: src/train_model.py and src/predict.py
- Full raw dataset: data/raw/
- Cleaned modeling table: outputs/processed_applications.csv (created by training)
- Metrics, confusion matrix, coefficients, and prediction examples: outputs/
- Oral answers: docs/TEACHER_QA.md
- Original source presentation and PDF: references/

The measured 50% cutoff result is 91.4% accuracy, 75.9% denial precision, and 18.0% denial recall. See outputs/RESULTS.md for counts and tradeoffs.
