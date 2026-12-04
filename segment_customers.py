"""Find customer segments using only behavioral features from the assigned data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from inspect_data import STUDENT_ID, USAGE_FEATURES, VARIANT, load_data


ROOT = Path(__file__).resolve().parent
SEED = 42


def main():
    usage = load_data()["usage"]
    features = usage[USAGE_FEATURES]
    if features.isna().any().any() or not np.isfinite(features.to_numpy()).all():
        raise ValueError("Usage features must be present and finite")
    if (features < 0).any().any():
        raise ValueError("Usage features must be nonnegative")

    # Standardization prevents tenge and minutes from dominating the distances.
    # Log scaling is a sensitivity comparison for skewed nonnegative features.
    representations = {
        "standard": StandardScaler().fit_transform(features),
        "log_standard": StandardScaler().fit_transform(np.log1p(features)),
    }
    comparison = []
    fitted = {}
    for transform, X in representations.items():
        for k in range(2, 9):
            model = KMeans(n_clusters=k, n_init=30, random_state=SEED).fit(X)
            score = float(silhouette_score(X, model.labels_))
            comparison.append({"transform": transform, "groups": k, "silhouette": score})
            fitted[transform, k] = model
            print(f"{transform:12s} k={k}: silhouette={score:.4f}", flush=True)

    # Silhouette is an internal selection heuristic; it is not the hidden-label ARI.
    best = max(comparison, key=lambda row: row["silhouette"])
    transform, k = best["transform"], best["groups"]
    X = representations[transform]
    model = fitted[transform, k]
    stability = []
    for seed in [7, 21, 84, 123, 2026]:
        other = KMeans(n_clusters=k, n_init=30, random_state=seed).fit_predict(X)
        stability.append({
            "seed": seed,
            "agreement_ari": float(adjusted_rand_score(model.labels_, other)),
        })

    # Relabel by median spending only to give segment numbers a readable order.
    order = (
        usage.assign(segment=model.labels_)
        .groupby("segment")["monthly_spend_tg"].median()
        .sort_values(kind="stable").index.tolist()
    )
    mapping = {old: new for new, old in enumerate(order)}
    labels = np.array([mapping[label] for label in model.labels_], dtype=int)
    output = pd.DataFrame({"customer_id": usage["customer_id"], "segment": labels})
    if len(output) != 2000 or not output["customer_id"].is_unique:
        raise ValueError("Expected 2,000 unique customers")
    if not 2 <= output["segment"].nunique() <= 8:
        raise ValueError("Expected 2 to 8 customer groups")
    output.to_csv(ROOT / "segments.csv", index=False)

    grouped = usage.assign(segment=labels).groupby("segment")
    profiles = grouped[USAGE_FEATURES].median().add_prefix("median_")
    profiles.insert(0, "customers", grouped.size())
    profiles.to_csv(ROOT / "segment_profiles.csv", index_label="segment")

    metrics = {
        "student_id": STUDENT_ID,
        "variant": VARIANT,
        "random_seed": SEED,
        "features": USAGE_FEATURES,
        "excluded_columns": {
            "customer_id": "Identifier, retained only to match output rows.",
            "account_number": "Billing identifier, not a behavioral measurement.",
        },
        "method": "KMeans with n_init=30",
        "selection": "Highest silhouette over k=2..8 and standard/log1p+standard scaling.",
        "comparison": comparison,
        "selected": best,
        "seed_stability": stability,
        "segment_sizes": {str(label): int(count) for label, count in grouped.size().items()},
        "limitation": "Internal silhouette and seed agreement do not measure hidden customer-type ARI.",
    }
    (ROOT / "segment_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"\nSelected: {transform}, {k} groups, silhouette={best['silhouette']:.4f}")
    print(f"Minimum agreement across seeds: {min(row['agreement_ari'] for row in stability):.4f}")
    print(profiles.round(2).to_string())
    print("Saved segments.csv, segment_profiles.csv and segment_metrics.json", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
