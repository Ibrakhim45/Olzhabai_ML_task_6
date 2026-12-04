"""Classify cleaned support messages and evaluate with duplicate-aware splits."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from inspect_data import STUDENT_ID, VARIANT, load_data


ROOT = Path(__file__).resolve().parent
SEED = 42
TOPICS = ["account", "billing", "device", "network"]


def clean_text(text):
    """Remove the helpdesk reference suffix; retain the customer's actual text."""
    text = re.sub(r"\s*Ref\s+KZ-[^\r\n]*$", "", text, flags=re.IGNORECASE)
    return " ".join(text.split())


def make_pipeline(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True,
            strip_accents="unicode",
        )),
        ("classifier", classifier),
    ])


def main():
    tables = load_data()
    train, test = tables["messages_train"], tables["messages_test"]
    X = train["text"].map(clean_text)
    X_test = test["text"].map(clean_text)
    y = train["topic"]
    groups = X.str.casefold()
    if X.eq("").any() or X_test.eq("").any():
        raise ValueError("Empty message after reference removal")
    if X.str.contains(r"\bRef\s+KZ-", case=False).any():
        raise ValueError("A training reference suffix remains")
    if X_test.str.contains(r"\bRef\s+KZ-", case=False).any():
        raise ValueError("A test reference suffix remains")

    # Identical cleaned messages stay together, including conflicting-label copies.
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    dev_idx, holdout_idx = next(outer.split(X, y, groups))
    X_dev, y_dev, groups_dev = X.iloc[dev_idx], y.iloc[dev_idx], groups.iloc[dev_idx]
    X_holdout, y_holdout = X.iloc[holdout_idx], y.iloc[holdout_idx]
    if set(groups_dev) & set(groups.iloc[holdout_idx]):
        raise ValueError("Identical cleaned messages overlap the holdout")

    candidates = {
        "logistic_C1": LogisticRegression(C=1.0, max_iter=2000, random_state=SEED),
        "logistic_C4": LogisticRegression(C=4.0, max_iter=2000, random_state=SEED),
        "linear_svc_C0.5": LinearSVC(C=0.5, max_iter=5000, random_state=SEED),
        "linear_svc_C1": LinearSVC(C=1.0, max_iter=5000, random_state=SEED),
        "linear_svc_C2": LinearSVC(C=2.0, max_iter=5000, random_state=SEED),
    }
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    folds = list(cv.split(X_dev, y_dev, groups_dev))
    comparison = {}
    print(f"Model selection: grouped 3-fold CV on {len(X_dev)} messages", flush=True)
    for name, classifier in candidates.items():
        pipeline = make_pipeline(classifier)
        scores = []
        for fit_idx, valid_idx in folds:
            fitted = clone(pipeline).fit(X_dev.iloc[fit_idx], y_dev.iloc[fit_idx])
            predicted = fitted.predict(X_dev.iloc[valid_idx])
            scores.append(float(f1_score(y_dev.iloc[valid_idx], predicted, average="macro")))
        comparison[name] = {
            "fold_macro_f1": scores,
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
        }
        print(f"  {name}: macro-F1={np.mean(scores):.4f} (+/- {np.std(scores):.4f})", flush=True)

    best_name = max(comparison, key=lambda name: comparison[name]["mean"])
    best = make_pipeline(candidates[best_name])
    best.fit(X_dev, y_dev)
    holdout_pred = best.predict(X_holdout)
    holdout_f1 = float(f1_score(y_holdout, holdout_pred, average="macro"))
    print(f"Selected: {best_name}")
    print(f"Untouched holdout: {len(X_holdout)} messages, macro-F1={holdout_f1:.4f}")
    print(classification_report(y_holdout, holdout_pred, labels=TOPICS, zero_division=0))

    # Refit the CV-selected model on all labeled messages after its one evaluation.
    best.fit(X, y)
    output = pd.DataFrame({"message_id": test["message_id"], "topic": best.predict(X_test)})
    if len(output) != 1200 or not output["message_id"].is_unique:
        raise ValueError("Expected 1,200 unique message IDs")
    if not output["topic"].isin(TOPICS).all():
        raise ValueError("Predictions contain an unknown topic")
    output.to_csv(ROOT / "topics.csv", index=False)

    vocabulary = best.named_steps["tfidf"].get_feature_names_out()
    classifier = best.named_steps["classifier"]
    top_terms = []
    for topic, coefficients in zip(classifier.classes_, classifier.coef_):
        top_indices = np.argsort(-coefficients, kind="stable")[:10]
        for rank, index in enumerate(top_indices, start=1):
            top_terms.append({
                "topic": topic, "rank": rank, "term": vocabulary[index],
                "coefficient": float(coefficients[index]),
            })
        print(f"{topic}: {', '.join(vocabulary[top_indices[:5]])}", flush=True)
    pd.DataFrame(top_terms).to_csv(ROOT / "topic_top_terms.csv", index=False)

    metrics = {
        "student_id": STUDENT_ID,
        "variant": VARIANT,
        "random_seed": SEED,
        "cleaning": "Remove trailing Ref KZ-... suffix and normalize whitespace.",
        "features": "TF-IDF word unigrams and bigrams; min_df=2; sublinear term frequency.",
        "split": "First fold of 5-fold StratifiedGroupKFold; group=casefolded cleaned text.",
        "development_rows": len(X_dev),
        "holdout_rows": len(X_holdout),
        "unique_cleaned_texts": int(groups.nunique()),
        "model_selection_cv": comparison,
        "selected_model": best_name,
        "holdout_macro_f1": holdout_f1,
        "holdout_classification_report": classification_report(
            y_holdout, holdout_pred, labels=TOPICS, output_dict=True, zero_division=0,
        ),
        "confusion_matrix_label_order": TOPICS,
        "holdout_confusion_matrix": confusion_matrix(y_holdout, holdout_pred, labels=TOPICS).tolist(),
        "predicted_topic_counts": {str(k): int(v) for k, v in output["topic"].value_counts().items()},
        "limitation": "Grouped historical validation cannot guarantee performance on next-quarter messages.",
        "output_rows": len(output),
    }
    (ROOT / "topic_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print("Saved topics.csv, topic_top_terms.csv and topic_metrics.json", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
