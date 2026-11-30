import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
import os
import joblib
import numpy as np
import pandas as pd
from src.models.preprocess import clip_ratios
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer





def tune_model():
    df = pd.read_csv("data/processed/credit_features.csv")
    X = df.drop(columns=["client_id", "default_next_month"])
    y = df["default_next_month"]

    # Same 80/20 stratified split as Week 3 for an exact apples-to-apples comparison
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ("clipper", FunctionTransformer(clip_ratios)),
        ("model", LGBMClassifier(random_state=42, verbose=-1))
    ])

    param_dist = {
        "model__n_estimators": [150, 250, 350],
        "model__learning_rate": [0.02, 0.03, 0.05],
        "model__num_leaves": [15, 23, 31],
        "model__max_depth": [4, 6, -1],
        "model__min_child_samples": [30, 50, 80],
        "model__subsample": [0.8, 1.0],
        "model__colsample_bytree": [0.7, 0.85, 1.0],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_dist,
        n_iter=20,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        random_state=42,
        verbose=1,
    )

    print("Running 5-fold stratified hyperparameter search (optimizing PR-AUC)...")
    search.fit(X_train, y_train)

    best_pipeline = search.best_estimator_
    val_probs = best_pipeline.predict_proba(X_val)[:, 1]

    roc = roc_auc_score(y_val, val_probs)
    pr = average_precision_score(y_val, val_probs)

    # Find optimal threshold maximizing F1-score on validation set
    precisions, recalls, thresholds = precision_recall_curve(y_val, val_probs)
    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / (
        precisions[:-1] + recalls[:-1] + 1e-12
    )
    best_idx = int(np.argmax(f1_scores))
    best_threshold = float(thresholds[best_idx])
    best_f1 = float(f1_scores[best_idx])
    default_f1 = float(f1_score(y_val, (val_probs >= 0.50).astype(int)))

    print("\n=== Week 4 Tuned LightGBM Results ===")
    print(f"Best CV PR-AUC  : {search.best_score_:.4f}")
    print(f"Best Params     : {search.best_params_}")
    print(f"Val ROC-AUC     : {roc:.4f} (Baseline: 0.7783)")
    print(f"Val PR-AUC      : {pr:.4f} (Baseline: 0.5512)")
    print(f"Default F1 @0.50: {default_f1:.4f}")
    print(f"Optimal Cutoff  : {best_threshold:.4f} -> F1: {best_f1:.4f}")

    # Save tuned pipeline + metadata bundle for SHAP & FastAPI
    os.makedirs("models", exist_ok=True)
    bundle = {
        "pipeline": best_pipeline,
        "threshold": best_threshold,
        "feature_names": list(X.columns),
        "metrics": {"roc_auc": round(roc, 4), "pr_auc": round(pr, 4), "f1": round(best_f1, 4)},
    }
    joblib.dump(bundle, "models/tuned_lgbm_bundle.pkl")
    print("\nSaved model bundle to models/tuned_lgbm_bundle.pkl")


if __name__ == "__main__":
    tune_model()