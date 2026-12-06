"""Example: python src/predict.py --annual-income 85000 --loan-amount 245000 --dti 33"""
import argparse
from pathlib import Path
import joblib
import pandas as pd

root = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--annual-income", required=True, type=float, help="dollars per year")
p.add_argument("--loan-amount", required=True, type=float, help="dollars")
p.add_argument("--dti", required=True, type=float, help="percent; 33 means 33 percent")
a = p.parse_args()
bundle = joblib.load(root / "models/loan_denial_pipeline.joblib")
row = pd.DataFrame([[a.annual_income / 1000, a.loan_amount / 1000, a.dti]], columns=bundle["features"])
probability = bundle["pipeline"].predict_proba(row)[0, 1]
print(f"Estimated recorded-denial probability: {probability:.1%}")
print("Model label at 50 percent cutoff:", "Denied" if probability >= .5 else "Approved")
