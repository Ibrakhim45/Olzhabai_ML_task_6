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

1. Standardized monthly_spend_tg, data_gb, voice_min, roaming_days and topups_per_month so units do not dominate distances; excluded customer_id and account_number (identifiers).
2. KMeans: compared k=2..8 with standard and log1p+standard scaling; chose 4 groups with standard scaling (highest silhouette 0.5457); seed agreement ARI=1.0000 across 5 other seeds, not hidden-label ARI.
   Segment 0: 300 budget customers; medians 2,976.5 tenge, 4.1 GB, 126 voice minutes.
   Segment 1: 610 voice-heavy customers; medians 893 voice minutes, 8.2 GB, 8,201.5 tenge.
   Segment 2: 387 roaming customers; medians 9 roaming days, 19.6 GB, 8,642 tenge.
   Segment 3: 703 data-heavy customers; medians 40.7 GB, 153 voice minutes, 8,676 tenge.
3. Ranked absolute billing residuals from 5-fold cross-fitted Huber regression on data_gb, voice_min, roaming_days and topups_per_month (scaled within folds); selected the top 40, minimum residual 2,644 tenge vs 827 for the next record; errors are unconfirmed without labels.

## Part C — Support messages

1. My estimate of macro-F1, and how I got it:
2. The words my model relies on most for each topic, and what that told me:
