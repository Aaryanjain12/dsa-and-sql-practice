import os
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def clip_ratios(X: pd.DataFrame) -> pd.DataFrame:
    """Cap extreme division spikes spotted during Week 2 EDA."""
    X_clean = X.copy()
    if "pay_to_bill_sept" in X_clean.columns:
        X_clean["pay_to_bill_sept"] = X_clean["pay_to_bill_sept"].clip(0.0, 5.0)
    if "util_ratio_sept" in X_clean.columns:
        X_clean["util_ratio_sept"] = X_clean["util_ratio_sept"].clip(-0.5, 2.0)
    return X_clean


def train_and_evaluate():
    data_path = "data/processed/credit_features.csv"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"{data_path} not found. Run src/data/features.py first.")

    df = pd.read_csv(data_path)

    # Separate features (X) and target (y), dropping non-predictive client_id
    X = df.drop(columns=["client_id", "default_next_month"])
    y = df["default_next_month"]

    # Stratified 80/20 split to preserve the ~22.1% default ratio
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Train shape: {X_train.shape} | Val shape: {X_val.shape}")
    print(f"Validation default rate: {y_val.mean():.4f}\n")

    # 1. Baseline Model: Logistic Regression (requires ratio clipping + feature scaling)
    lr_pipeline = Pipeline([
        ("clipper", FunctionTransformer(clip_ratios)),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))
    ])
    lr_pipeline.fit(X_train, y_train)
    lr_probs = lr_pipeline.predict_proba(X_val)[:, 1]

    lr_roc = roc_auc_score(y_val, lr_probs)
    lr_pr = average_precision_score(y_val, lr_probs)

    # 2. Tree Model: LightGBM Classifier
    lgbm_pipeline = Pipeline([
        ("clipper", FunctionTransformer(clip_ratios)),
        ("model", LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            verbose=-1
        ))
    ])
    lgbm_pipeline.fit(X_train, y_train)
    lgbm_probs = lgbm_pipeline.predict_proba(X_val)[:, 1]

    lgbm_roc = roc_auc_score(y_val, lgbm_probs)
    lgbm_pr = average_precision_score(y_val, lgbm_probs)

    # Print benchmark comparison
    print("=== Week 3 Validation Benchmark ===")
    print(f"Logistic Regression -> ROC-AUC: {lr_roc:.4f} | PR-AUC: {lr_pr:.4f}")
    print(f"LightGBM Baseline   -> ROC-AUC: {lgbm_roc:.4f} | PR-AUC: {lgbm_pr:.4f}")

    # Save LightGBM pipeline locally
    os.makedirs("models", exist_ok=True)
    model_path = "models/baseline_lgbm.pkl"
    joblib.dump(lgbm_pipeline, model_path)
    print(f"\nSaved LightGBM pipeline to {model_path}")


if __name__ == "__main__":
    train_and_evaluate()