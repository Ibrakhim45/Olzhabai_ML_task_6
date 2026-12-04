"""Rank suspicious billing/usage combinations using cross-fitted robust regression."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from inspect_data import STUDENT_ID, VARIANT, load_data


ROOT = Path(__file__).resolve().parent
SEED = 42
PREDICTORS = ["data_gb", "voice_min", "roaming_days", "topups_per_month"]
CHECK_COUNT = 40


def main():
    usage = load_data()["usage"]
    X = usage[PREDICTORS]
    y = usage["monthly_spend_tg"].to_numpy(dtype=float)
    if not np.isfinite(X.to_numpy()).all() or not np.isfinite(y).all():
        raise ValueError("Billing and usage values must be present and finite")

    # A record's expected bill is predicted by a model that did not see that record.
    # Huber loss reduces the influence of large errors when fitting the relationship.
    expected_spend = np.full(len(usage), np.nan)
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (fit_idx, valid_idx) in enumerate(folds.split(X), start=1):
        model = make_pipeline(StandardScaler(), HuberRegressor(max_iter=2000))
        model.fit(X.iloc[fit_idx], y[fit_idx])
        expected_spend[valid_idx] = model.predict(X.iloc[valid_idx])
        print(f"Fold {fold}/5: scored {len(valid_idx)} records", flush=True)

    residual = y - expected_spend
    absolute_error = np.abs(residual)
    mad_scale = float(1.4826 * np.median(np.abs(residual - np.median(residual))))
    if not np.isfinite(mad_scale) or mad_scale <= 0:
        raise ValueError("Cannot estimate a positive robust residual scale")
    score = absolute_error / mad_scale
    ranking = np.argsort(-score, kind="stable")
    chosen = ranking[:CHECK_COUNT]
    output = usage.iloc[chosen][["customer_id"]].reset_index(drop=True)
    if len(output) != CHECK_COUNT or not output["customer_id"].is_unique:
        raise ValueError("Expected exactly 40 unique customer IDs")
    if not np.isfinite(score).all():
        raise ValueError("Anomaly scores must be finite")
    output.to_csv(ROOT / "unusual.csv", index=False)

    diagnostics = usage[["customer_id", "monthly_spend_tg", *PREDICTORS]].copy()
    diagnostics["expected_spend_tg"] = expected_spend
    diagnostics["residual_tg"] = residual
    diagnostics["absolute_error_tg"] = absolute_error
    diagnostics["anomaly_score"] = score
    diagnostics["selected_for_review"] = False
    diagnostics.loc[chosen, "selected_for_review"] = True
    diagnostics.iloc[ranking].to_csv(ROOT / "unusual_diagnostics.csv", index=False)

    metrics = {
        "student_id": STUDENT_ID,
        "variant": VARIANT,
        "random_seed": SEED,
        "method": "5-fold cross-fitted StandardScaler + HuberRegressor",
        "predictors": PREDICTORS,
        "predicted_column": "monthly_spend_tg",
        "excluded_columns": ["customer_id", "account_number"],
        "score": "Absolute out-of-fold billing residual divided by 1.4826 * residual MAD.",
        "selection": "40 highest scores; stable input order breaks ties.",
        "robust_residual_scale_tg": mad_scale,
        "median_absolute_error_tg": float(np.median(absolute_error)),
        "smallest_selected_absolute_error_tg": float(absolute_error[ranking[39]]),
        "largest_unselected_absolute_error_tg": float(absolute_error[ranking[40]]),
        "selected_records": len(output),
        "limitation": "Atypical billing relationships are suspicious, not confirmed errors; no error labels are available.",
    }
    (ROOT / "unusual_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Median absolute billing residual: {np.median(absolute_error):.1f} tenge")
    print(f"Smallest selected residual: {absolute_error[ranking[39]]:.1f} tenge")
    print(f"Largest unselected residual: {absolute_error[ranking[40]]:.1f} tenge")
    print("Saved unusual.csv (40 IDs), unusual_diagnostics.csv and unusual_metrics.json")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
