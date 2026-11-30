import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
import joblib
import numpy as np
import pandas as pd
import shap

FEATURE_LABELS = {
    "pay_0": "September Repayment Status",
    "pay_2": "August Repayment Status",
    "pay_3": "July Repayment Status",
    "pay_4": "June Repayment Status",
    "pay_5": "May Repayment Status",
    "pay_6": "April Repayment Status",
    "months_delayed_count": "Total Delayed Months (Last 6M)",
    "util_ratio_sept": "September Credit Utilization",
    "pay_to_bill_sept": "September Payment-to-Bill Ratio",
    "bill_trend": "6-Month Balance Trend",
    "limit_bal": "Total Credit Limit",
    "bill_amt1": "September Statement Balance",
    "pay_amt1": "September Payment Amount",
    "age": "Applicant Age",
}


class CreditRiskExplainer:
    def __init__(self, bundle_path: str = "models/tuned_lgbm_bundle.pkl"):
        bundle = joblib.load(bundle_path)
        self.pipeline = bundle["pipeline"]
        self.threshold = bundle["threshold"]
        self.feature_names = bundle["feature_names"]
        self.clipper = self.pipeline.named_steps["clipper"]
        self.model = self.pipeline.named_steps["model"]
        self.explainer = shap.TreeExplainer(self.model)

    def score_and_explain(self, applicant_df: pd.DataFrame, top_k: int = 3) -> dict:
        # Ensure exact column ordering expected by the model
        X = applicant_df[self.feature_names]
        prob = float(self.pipeline.predict_proba(X)[0, 1])

        if prob >= max(0.50, self.threshold * 1.6):
            risk_tier = "HIGH"
        elif prob >= self.threshold:
            risk_tier = "MEDIUM"
        else:
            risk_tier = "LOW"

        # Transform features through clipper before passing to TreeExplainer
        X_clipped = self.clipper.transform(X)
        shap_vals = self.explainer.shap_values(X_clipped)

        # Handle binary SHAP output format across SHAP versions
        if isinstance(shap_vals, list):
            row_shap = np.asarray(shap_vals[1])[0]
        else:
            arr = np.asarray(shap_vals)
            row_shap = arr[0, :, 1] if arr.ndim == 3 else arr[0]

        # Rank features by largest positive contribution to default risk
        drivers = []
        for idx, feat in enumerate(self.feature_names):
            impact = float(row_shap[idx])
            val = float(X_clipped.iloc[0, idx])
            drivers.append({
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "value": round(val, 4),
                "shap_impact": round(impact, 4),
                "direction": "INCREASES_RISK" if impact > 0 else "REDUCES_RISK",
            })

        drivers_sorted = sorted(drivers, key=lambda d: abs(d["shap_impact"]), reverse=True)

        return {
            "default_probability": round(prob, 4),
            "decision_threshold": round(self.threshold, 4),
            "flagged_default": prob >= self.threshold,
            "risk_tier": risk_tier,
            "top_drivers": drivers_sorted[:top_k],
        }


if __name__ == "__main__":
    df = pd.read_csv("data/processed/credit_features.csv")
    explainer = CreditRiskExplainer()

    # Test on one high-risk borrower (row 0) and one delayed borrower
    sample_idx = df[df["months_delayed_count"] >= 3].index[0]
    sample_row = df.iloc[[sample_idx]]
    result = explainer.score_and_explain(sample_row)

    print(f"=== SHAP Explanation for Client ID {int(sample_row['client_id'].iloc[0])} ===")
    print(f"Default Probability : {result['default_probability']} (Cutoff: {result['decision_threshold']})")
    print(f"Risk Tier           : {result['risk_tier']} | Flagged: {result['flagged_default']}")
    print("Top 3 Drivers:")
    for d in result["top_drivers"]:
        sign = "+" if d["shap_impact"] > 0 else ""
        print(f"  - {d['label']} ({d['feature']}={d['value']}): {sign}{d['shap_impact']} ({d['direction']})")