# Teacher Q&A

## What is the project?
A binary classification demonstration using public 2024 HMDA mortgage application records for Vermont home-purchase loans. It predicts the recorded lender action: Approved (1 or 2) versus Denied (3).

## Where is the code and data?
Training/evaluation code: src/train_model.py. Prediction code: src/predict.py. Complete 99-column CSV: data/raw/. Original PDF and PPTX: references/. Run outputs: outputs/.

## What tools did you use?
Python 3, pandas (CSV preparation), scikit-learn (stratified split, scaling, majority baseline, logistic regression and metrics), joblib (saved model). Exact versions are in requirements.txt.

## What is accuracy, precision, recall?
Accuracy is the fraction of all test labels predicted correctly. At 50%, this run gives 91.4% accuracy, 75.9% denial precision, 18.0% denial recall, and 29.1% denial F1. ROC AUC is 0.701; average precision is 0.408. Denial precision is the fraction of predicted denials that were recorded denials. Denial recall is the fraction of recorded denials caught. Full counts are in outputs/RESULTS.md and outputs/metrics.json.

## Why is accuracy not enough?
About 90% of usable cases are approvals, so an always-approve baseline gets 90.1% accuracy while detecting zero denials. At 50%, the model catches 22 of 122 denials and misses 100.

## What does changing the threshold do?
At 25%, the model catches 45 denials rather than 22, but flags 48 approvals rather than 7. Precision is 48.4%, recall 36.9%, and accuracy 89.9%. The fitted model is the same; only the score cutoff changes.

## What are the limitations?
One state and year; only three inputs; rows with missing data removed; approximate DTI band values; imbalanced classes; no later-year/other-state validation or fairness audit. This estimates historical actions, not repayment/default. Educational example only, not a lending tool.

## Example command
    python src/predict.py --annual-income 85000 --loan-amount 245000 --dti 55
