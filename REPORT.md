# Task 6 report

Student ID: S24072586
Variant: 2

## Part A — Who will leave?

1. Used: city, plan, contract, age, tenure_months, monthly_fee_tg, data_used_gb, support_calls_90d, late_payments_12m, outages_90d.
   Excluded customer_id (identifier), days_since_last_login (export-date measurement leaks post-snapshot information in train), and churned (target, not a feature).
2. Precision at 10%: 0.5333 (64 leavers among the top 120) on a stratified 20% holdout, seed 42.
   Selected HistGradientBoosting (7 leaves) by 3-fold CV on the other 80% (mean 0.5146); preprocessing was fitted within each fold, and the holdout was not used for selection.
3. Limit: a random June holdout cannot measure distribution changes between June and September; the hidden-test score may differ.

## Part B — Customer types, and records to check

1. What I did to the columns before clustering, and why:
2. How I chose the number of groups, and one line per group:
3. How I decided which records are suspicious:

## Part C — Support messages

1. My estimate of macro-F1, and how I got it:
2. The words my model relies on most for each topic, and what that told me:
