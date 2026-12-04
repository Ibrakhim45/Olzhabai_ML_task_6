"""Inspect the assigned data without changing the source CSV files."""

from pathlib import Path

import pandas as pd


STUDENT_ID = "S24072586"
VARIANT = int(STUDENT_ID.removeprefix("S")) % 4
DATA_DIR = Path(__file__).resolve().parent / "data" / f"variant_{VARIANT}"

CHURN_FEATURES = [
    "city", "plan", "contract", "age", "tenure_months", "monthly_fee_tg",
    "data_used_gb", "support_calls_90d", "late_payments_12m", "outages_90d",
    "days_since_last_login",
]
USAGE_FEATURES = [
    "monthly_spend_tg", "data_gb", "voice_min", "roaming_days", "topups_per_month",
]
SCHEMAS = {
    "churn_train": ["customer_id", *CHURN_FEATURES, "churned"],
    "churn_test": ["customer_id", *CHURN_FEATURES],
    "usage": ["customer_id", "account_number", *USAGE_FEATURES],
    "messages_train": ["message_id", "text", "topic"],
    "messages_test": ["message_id", "text"],
}
EXPECTED_ROWS = {
    "churn_train": 6000, "churn_test": 4000, "usage": 2000,
    "messages_train": 1600, "messages_test": 1200,
}


def load_data():
    """Load only this student's variant and check the basic file structure."""
    tables = {}
    for name, columns in SCHEMAS.items():
        df = pd.read_csv(DATA_DIR / f"{name}.csv")
        if list(df.columns) != columns:
            raise ValueError(f"{name}: unexpected columns: {list(df.columns)}")
        if len(df) != EXPECTED_ROWS[name]:
            raise ValueError(f"{name}: expected {EXPECTED_ROWS[name]} rows, got {len(df)}")
        id_column = columns[0]
        if df[id_column].isna().any() or df[id_column].duplicated().any():
            raise ValueError(f"{name}: missing or repeated identifiers")
        tables[name] = df

    for prefix, id_column in [("churn", "customer_id"), ("messages", "message_id")]:
        train_ids = set(tables[f"{prefix}_train"][id_column])
        test_ids = set(tables[f"{prefix}_test"][id_column])
        if train_ids & test_ids:
            raise ValueError(f"{prefix}: identifiers overlap between train and test")

    if not tables["churn_train"]["churned"].isin([0, 1]).all():
        raise ValueError("churn_train: unexpected target values")
    topics = {"billing", "network", "device", "account"}
    if set(tables["messages_train"]["topic"]) != topics:
        raise ValueError("messages_train: missing or unexpected topics")
    return tables


def main():
    tables = load_data()
    print(f"Student ID: {STUDENT_ID} | Variant: {VARIANT}")
    print(f"Data folder: {DATA_DIR}\n")

    for name, df in tables.items():
        print(f"{name}: {len(df)} rows, {len(df.columns)} columns")
        print(f"  Missing values: {df.isna().sum().sum()}")
        print(f"  Duplicate IDs: {df.iloc[:, 0].duplicated().sum()}")

    print("\nPart A: target distribution")
    counts = tables["churn_train"]["churned"].value_counts().sort_index()
    for label, count in counts.items():
        print(f"  churned={label}: {count} ({count / counts.sum():.2%})")
    print("  Exclude customer_id: identifier, not a behavioral feature.")
    print("  Exclude days_since_last_login: measured at different export dates;")
    print("  training values can contain information from after the prediction date.")

    print("\nPart B: behavioral feature ranges")
    print(tables["usage"][USAGE_FEATURES].describe().round(2).to_string())
    print("  Exclude customer_id and account_number from clustering.")
    print("  Compare feature scaling before choosing clusters.")

    print("\nPart C: topic distribution")
    print(tables["messages_train"]["topic"].value_counts().to_string())
    for name in ["messages_train", "messages_test"]:
        has_reference = tables[name]["text"].str.contains(r"\bRef\s+KZ-", regex=True)
        print(f"  {name}: reference line present in {has_reference.mean():.1%} of messages")
    print("  Remove the system reference suffix before text classification.")
    print("\nChecks passed. Source files were only read; no models were trained.")


if __name__ == "__main__":
    main()
