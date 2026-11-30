import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
from fastapi import FastAPI, HTTPException

from src.api.schemas import BorrowerRequest, ScoreResponse
from src.models.explain import CreditRiskExplainer

app = FastAPI(
    title="Explainable Credit Default Scoring Engine",
    description="Real-time credit risk scoring with LightGBM and SHAP explanations.",
    version="1.0.0",
)

explainer: CreditRiskExplainer | None = None


@app.on_event("startup")
def load_model():
    global explainer
    explainer = CreditRiskExplainer("models/tuned_lgbm_bundle.pkl")


def build_feature_row(req: BorrowerRequest) -> pd.DataFrame:
    """Replicate vw_credit_features SQL transformations for live inference."""
    education_clean = 4 if req.education in (0, 5, 6) else req.education
    marriage_clean = 3 if req.marriage == 0 else req.marriage

    util_ratio_sept = round(req.bill_amt1 / req.limit_bal, 4)
    pay_to_bill_sept = (
        1.0 if req.bill_amt1 <= 0 else round(req.pay_amt1 / req.bill_amt1, 4)
    )

    pay_statuses = [req.pay_0, req.pay_2, req.pay_3, req.pay_4, req.pay_5, req.pay_6]
    months_delayed_count = sum(1 for p in pay_statuses if p > 0)
    bill_trend = req.bill_amt1 - req.bill_amt6

    row = {
        "limit_bal": req.limit_bal,
        "sex": req.sex,
        "education_clean": education_clean,
        "marriage_clean": marriage_clean,
        "age": req.age,
        "pay_0": req.pay_0,
        "pay_2": req.pay_2,
        "pay_3": req.pay_3,
        "pay_4": req.pay_4,
        "pay_5": req.pay_5,
        "pay_6": req.pay_6,
        "bill_amt1": req.bill_amt1,
        "bill_amt2": req.bill_amt2,
        "bill_amt3": req.bill_amt3,
        "bill_amt4": req.bill_amt4,
        "bill_amt5": req.bill_amt5,
        "bill_amt6": req.bill_amt6,
        "pay_amt1": req.pay_amt1,
        "pay_amt2": req.pay_amt2,
        "pay_amt3": req.pay_amt3,
        "pay_amt4": req.pay_amt4,
        "pay_amt5": req.pay_amt5,
        "pay_amt6": req.pay_amt6,
        "util_ratio_sept": util_ratio_sept,
        "pay_to_bill_sept": pay_to_bill_sept,
        "months_delayed_count": months_delayed_count,
        "bill_trend": bill_trend,
    }
    return pd.DataFrame([row])


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": explainer is not None,
        "threshold": round(explainer.threshold, 4) if explainer else None,
    }


@app.post("/score", response_model=ScoreResponse)
def score_applicant(request: BorrowerRequest):
    if explainer is None:
        raise HTTPException(status_code=503, detail="Model bundle not initialized.")
    df_row = build_feature_row(request)
    return explainer.score_and_explain(df_row, top_k=3)