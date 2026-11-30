# Explainable Credit Default Scoring Engine

An end-to-end credit risk scoring system built with **PostgreSQL, LightGBM, SHAP, FastAPI, and Docker**.

## System Architecture
1. **Data Layer (PostgreSQL):** Idempotent ingestion (`src/data/ingest.py`) into `credit_risk_db` with SQL-based feature engineering (`vw_credit_features`) handling undocumented category codes (`education`, `marriage`) and behavioral ratios (`util_ratio_sept`, `pay_to_bill_sept`, `months_delayed_count`, `bill_trend`).
2. **Modeling & Tuning (Scikit-Learn + LightGBM):** Stratified 80/20 splitting preserving the 22.12% default rate, 5-fold cross-validation optimizing PR-AUC, and F1-optimal decision threshold calibration (`0.2607`).
3. **Explainability (SHAP):** Real-time `shap.TreeExplainer` integration returning the top 3 applicant-specific risk drivers alongside every risk tier (`LOW` / `MEDIUM` / `HIGH`).
4. **Serving (FastAPI + Docker):** Pydantic-validated REST API (`/health`, `/score`) packaged for containerized deployment.

## Validation Benchmark (20% Stratified Holdout, Base Rate = 22.12%)

| Model | ROC-AUC | PR-AUC | Decision Threshold | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression (Balanced Baseline) | 0.7441 | 0.5037 | 0.5000 | — |
| LightGBM Baseline | 0.7783 | 0.5512 | 0.5000 | 0.4659 |
| **LightGBM Tuned (5-Fold CV)** | **0.7811** | **0.5595** | **0.2607** | **0.5451** |

## Quickstart (Local API)
```bash
pip install -r requirements.txt
uvicorn src.api.main:app --reload
# Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)