"# Daily DSA & SQL Practice" 
# Explainable Credit Default Scoring Engine

An end-to-end credit risk scoring system built with PostgreSQL, LightGBM, SHAP, and FastAPI.

## Week 3 Validation Benchmark (20% Stratified Holdout, Base Rate = 22.12%)

| Model | ROC-AUC | PR-AUC |
| :--- | :---: | :---: |
| Logistic Regression (Balanced Baseline) | 0.7441 | 0.5037 |
| **LightGBM Baseline** | **0.7783** | **0.5512** |