"# Daily DSA & SQL Practice" 
# Explainable Credit Default Scoring Engine

An end-to-end credit risk scoring system built with PostgreSQL, LightGBM, SHAP, and FastAPI.

## Validation Benchmark (20% Stratified Holdout, Base Rate = 22.12%)

| Model | ROC-AUC | PR-AUC | Optimal Threshold | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression (Balanced Baseline) | 0.7441 | 0.5037 | 0.5000 | — |
| LightGBM Baseline | 0.7783 | 0.5512 | 0.5000 | 0.4659 |
| **LightGBM Tuned (5-Fold CV)** | **0.7811** | **0.5595** | **0.2607** | **0.5451** |

## Explainability (SHAP)
Every scored applicant receives real-time per-prediction Shapley values (`shap.TreeExplainer`) surfacing the top 3 financial drivers behind their risk tier.