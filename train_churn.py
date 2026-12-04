"""Select a churn model, evaluate once on a holdout, and score test customers."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from inspect_data import CHURN_FEATURES, STUDENT_ID, VARIANT, load_data


ROOT = Path(__file__).resolve().parent
SEED = 42
FEATURES = [column for column in CHURN_FEATURES if column != "days_since_last_login"]
CATEGORICAL = ["city", "plan", "contract"]
NUMERIC = [column for column in FEATURES if column not in CATEGORICAL]


def precision_at_10_percent(y_true, scores):
    """Share of leavers among the highest-scoring 10% (stable tie ordering)."""
    count = max(1, int(np.ceil(len(y_true) * 0.10)))
    selected = np.argsort(-np.asarray(scores), kind="stable")[:count]
    return float(np.asarray(y_true)[selected].mean())


def make_pipeline(model):
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ])
    return Pipeline([("preprocess", preprocess), ("model", model)])


def main():
    tables = load_data()
    train, test = tables["churn_train"], tables["churn_test"]
    X, y = train[FEATURES], train["churned"]
    X_dev, X_holdout, y_dev, y_holdout = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED,
    )
    candidates = {
        "logistic_regression": LogisticRegression(C=1.0, max_iter=2000, random_state=SEED),
        "hist_gradient_boosting_15": HistGradientBoostingClassifier(
            max_iter=200, max_leaf_nodes=15, learning_rate=0.05,
            l2_regularization=5.0, early_stopping=False, random_state=SEED,
        ),
        "hist_gradient_boosting_7": HistGradientBoostingClassifier(
            max_iter=200, max_leaf_nodes=7, learning_rate=0.05,
            l2_regularization=10.0, early_stopping=False, random_state=SEED,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=8, max_features=0.8,
            n_jobs=1, random_state=SEED,
        ),
    }
    folds = list(StratifiedKFold(
        n_splits=3, shuffle=True, random_state=SEED,
    ).split(X_dev, y_dev))
    comparison = {}
    print("Model selection: 3-fold CV on 4,800 development rows", flush=True)
    for name, model in candidates.items():
        pipeline = make_pipeline(model)
        fold_scores = []
        for fit_idx, valid_idx in folds:
            fitted = clone(pipeline).fit(X_dev.iloc[fit_idx], y_dev.iloc[fit_idx])
            scores = fitted.predict_proba(X_dev.iloc[valid_idx])[:, 1]
            fold_scores.append(precision_at_10_percent(y_dev.iloc[valid_idx], scores))
        comparison[name] = {
            "fold_precision_at_10_percent": fold_scores,
            "mean": float(np.mean(fold_scores)),
            "std": float(np.std(fold_scores)),
        }
        print(f"  {name}: {np.mean(fold_scores):.4f} (+/- {np.std(fold_scores):.4f})", flush=True)

    best_name = max(comparison, key=lambda name: comparison[name]["mean"])
    best = make_pipeline(candidates[best_name])
    best.fit(X_dev, y_dev)
    holdout_scores = best.predict_proba(X_holdout)[:, 1]
    holdout_precision = precision_at_10_percent(y_holdout, holdout_scores)
    top_count = int(np.ceil(len(y_holdout) * 0.10))
    print(f"Selected: {best_name}", flush=True)
    print(f"Untouched holdout precision@10%: {holdout_precision:.4f} "
          f"({round(holdout_precision * top_count)}/{top_count} leavers)", flush=True)

    # The holdout is used only for evaluation, not for choosing another model.
    best.fit(X, y)
    test_scores = best.predict_proba(test[FEATURES])[:, 1]
    output = pd.DataFrame({"customer_id": test["customer_id"], "score": test_scores})
    if len(output) != 4000 or not output["customer_id"].is_unique:
        raise ValueError("Output must contain 4,000 unique customers")
    if not np.isfinite(test_scores).all() or not output["score"].between(0, 1).all():
        raise ValueError("Scores must be finite probabilities between 0 and 1")
    output.to_csv(ROOT / "churn_scores.csv", index=False)

    metrics = {
        "student_id": STUDENT_ID,
        "variant": VARIANT,
        "random_seed": SEED,
        "features": FEATURES,
        "excluded_columns": {
            "customer_id": "Identifier; retained only for output matching.",
            "days_since_last_login": "Measured at export, after the outcome period in train; temporal leakage.",
            "churned": "Target label, never an input feature.",
        },
        "development_rows": len(X_dev),
        "holdout_rows": len(X_holdout),
        "model_selection_cv": comparison,
        "selected_model": best_name,
        "holdout_precision_at_10_percent": holdout_precision,
        "holdout_top_count": top_count,
        "holdout_top_leavers": round(holdout_precision * top_count),
        "holdout_churn_rate": float(y_holdout.mean()),
        "limitation": "Random June holdout cannot measure June-to-September distribution shift.",
        "output_rows": len(output),
    }
    (ROOT / "churn_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print("Saved churn_scores.csv and churn_metrics.json", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
