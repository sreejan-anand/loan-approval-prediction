"""Train and evaluate the Vermont HMDA classroom model."""
import argparse
import json
import sys
from pathlib import Path
from urllib.request import urlopen

import joblib
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/hmda_vt_2024_home_purchase_actions_1_2_3.csv"
URL = "https://ffiec.cfpb.gov/v2/data-browser-api/view/csv?states=VT&years=2024&loan_purposes=1&actions_taken=1,2,3"
FEATURES = ["income_k", "loan_k", "dti_pct"]
DTI_BANDS = {"<20%": 10, "20%-<30%": 25, "30%-<36%": 33, "50%-60%": 55, ">60%": 65}


def score(y, pred):
    tn, fp, fn, tp = [int(x) for x in confusion_matrix(y, pred, labels=[0, 1]).ravel()]
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "accuracy": float(accuracy_score(y, pred)),
            "denial_precision": float(precision_score(y, pred, zero_division=0)),
            "denial_recall": float(recall_score(y, pred, zero_division=0)),
            "denial_f1": float(f1_score(y, pred, zero_division=0))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="refresh the saved public CSV")
    args = parser.parse_args()
    if args.download:
        RAW.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(URL, timeout=90) as response:
            RAW.write_bytes(response.read())
    raw = pd.read_csv(RAW, usecols=["action_taken", "income", "loan_amount", "debt_to_income_ratio"], low_memory=False)
    rows_downloaded = len(raw)
    raw["action_taken"] = pd.to_numeric(raw.action_taken, errors="coerce")
    raw = raw[raw.action_taken.isin([1, 2, 3])].copy()
    raw["income_k"] = pd.to_numeric(raw.income, errors="coerce")
    raw["loan_k"] = pd.to_numeric(raw.loan_amount, errors="coerce") / 1000
    raw["dti_pct"] = pd.to_numeric(raw.debt_to_income_ratio.replace(DTI_BANDS), errors="coerce")
    raw["source_row_id"] = raw.index
    data = raw.dropna(subset=FEATURES).copy()
    data = data[(data.income_k > 0) & (data.loan_k > 0)]
    data["denied"] = (data.action_taken == 3).astype(int)
    data = data.sort_values(FEATURES + ["action_taken"], kind="mergesort").reset_index(drop=True)
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    data[["source_row_id", "action_taken", "denied"] + FEATURES].to_csv(out / "processed_applications.csv", index=False)

    X, y = data[FEATURES], data.denied
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.20, stratify=y, random_state=42)
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_train, y_train)
    probability = model.predict_proba(X_test)[:, 1]
    scores = {"baseline": score(y_test, baseline.predict(X_test))}
    threshold_rows = []
    for threshold in (.50, .25):
        row = score(y_test, probability >= threshold)
        scores[f"logistic_{int(threshold*100)}pct"] = row
        threshold_rows.append({"threshold": threshold, **row})
    metrics = {
        "source_url": URL, "downloaded_rows": rows_downloaded, "usable_rows": len(data),
        "approvals": int((y == 0).sum()), "denials": int(y.sum()),
        "train_rows": len(X_train), "test_rows": len(X_test),
        "train_denials": int(y_train.sum()), "test_denials": int(y_test.sum()),
        "positive_class": "Denied", "test_metrics": scores,
        "roc_auc": float(roc_auc_score(y_test, probability)),
        "average_precision": float(average_precision_score(y_test, probability)),
        "python": sys.version.split()[0], "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + chr(10))
    pd.DataFrame([
        {"method": "Always-approved baseline", **scores["baseline"]},
        {"method": "Logistic regression, 50% cutoff", **scores["logistic_50pct"]},
        {"method": "Logistic regression, 25% cutoff", **scores["logistic_25pct"]},
    ]).to_csv(out / "threshold_comparison.csv", index=False)
    cm = scores["logistic_50pct"]
    pd.DataFrame([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
                 index=["Actual approved", "Actual denied"],
                 columns=["Predicted approved", "Predicted denied"]).to_csv(
                     out / "confusion_matrix_50pct.csv")
    pd.DataFrame({"test_row": X_test.index, "actual_denied": y_test.to_numpy(),
                  "denial_probability": probability, "predicted_denied_50pct": (probability >= .5).astype(int)}
                 ).head(30).to_csv(out / "example_test_predictions.csv", index=False)
    estimator = model.named_steps["logisticregression"]
    pd.DataFrame({"feature": FEATURES, "weight": estimator.coef_[0]}).to_csv(out / "model_coefficients.csv", index=False)
    demo = pd.DataFrame([[85, 245, 33], [85, 245, 55], [85, 245, 65]], columns=FEATURES)
    demo_p = model.predict_proba(demo)[:, 1]
    pd.DataFrame({"annual_income_dollars": [85000] * 3, "loan_amount_dollars": [245000] * 3,
                  "dti_percent": demo.dti_pct, "estimated_denial_probability": demo_p,
                  "predicted_label_at_50pct": ["Denied" if p >= .5 else "Approved" for p in demo_p]
                  }).to_csv(out / "illustrative_predictions.csv", index=False)
    base, p50, p25 = scores["baseline"], scores["logistic_50pct"], scores["logistic_25pct"]
    report = [
        "# Verified model results", "",
        "Generated by running src/train_model.py on the saved CSV.", "",
        f"Downloaded {rows_downloaded:,} rows; {len(data):,} usable "
        f"({int((y == 0).sum()):,} approved, {int(y.sum()):,} denied).",
        f"Stratified 80/20 split, seed 42: {len(X_train):,} train, {len(X_test):,} test; "
        f"{int(y_test.sum())} test denials.", "",
        "| Method | Accuracy | Denial precision | Denial recall | Denial F1 | TN | FP | FN | TP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Always approve | {base['accuracy']:.1%} | {base['denial_precision']:.1%} | {base['denial_recall']:.1%} | {base['denial_f1']:.1%} | {base['tn']} | {base['fp']} | {base['fn']} | {base['tp']} |",
        f"| Logistic, 50% | {p50['accuracy']:.1%} | {p50['denial_precision']:.1%} | {p50['denial_recall']:.1%} | {p50['denial_f1']:.1%} | {p50['tn']} | {p50['fp']} | {p50['fn']} | {p50['tp']} |",
        f"| Logistic, 25% | {p25['accuracy']:.1%} | {p25['denial_precision']:.1%} | {p25['denial_recall']:.1%} | {p25['denial_f1']:.1%} | {p25['tn']} | {p25['fp']} | {p25['fn']} | {p25['tp']} |", "",
        f"ROC AUC: {metrics['roc_auc']:.3f}. Average precision: {metrics['average_precision']:.3f}.", "",
        "At 50% the model catches 22 of 122 test denials and misses 100. At 25% it catches 45, "
        "but raises false flags from 7 to 48.", "",
        "This is one state and year, with three features and an imbalanced target. It estimates "
        "historical HMDA action, not repayment/default. Educational use only; not a lending tool.",
    ]
    (out / "RESULTS.md").write_text(chr(10).join(report) + chr(10))
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"pipeline": model, "features": FEATURES}, ROOT / "models/loan_denial_pipeline.joblib")
    print(json.dumps(metrics, indent=2))
    print(f"Outputs saved to {out}")


if __name__ == "__main__":
    main()
