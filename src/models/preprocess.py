import pandas as pd


def clip_ratios(X: pd.DataFrame) -> pd.DataFrame:
    """Cap extreme division spikes spotted during Week 2 EDA."""
    X_clean = X.copy()
    if "pay_to_bill_sept" in X_clean.columns:
        X_clean["pay_to_bill_sept"] = X_clean["pay_to_bill_sept"].clip(0.0, 5.0)
    if "util_ratio_sept" in X_clean.columns:
        X_clean["util_ratio_sept"] = X_clean["util_ratio_sept"].clip(-0.5, 2.0)
    return X_clean