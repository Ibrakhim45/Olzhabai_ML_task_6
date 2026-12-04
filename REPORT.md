# Task 6 report

Student ID: S24072586
Variant: 2

## Part A - Who will leave?

1. For prediction, I used city, plan, contract, age, tenure_months, monthly_fee_tg, data_used_gb, support_calls_90d, late_payments_12m and outages_90d.
2. I excluded customer_id because it is just an identifier. I used churned as the target, not as an input feature.
3. I removed days_since_last_login because the training values were measured after the churn period, which would give the model information from the future.
4. I compared models using 3-fold cross-validation on 80% of the data and selected HistGradientBoosting.
5. I kept the remaining 20% as a stratified holdout (seed 42) for the final independent evaluation, not for model selection.
6. Among the 120 customers with the highest predicted risk, 64 actually left, giving precision at 10% = 0.5333.
7. On this holdout, the model helps select customers for calls better than random selection.
8. The evaluation used June data, so the same result is not guaranteed for September customers.

## Part B - Customer groups and records to check

1. I used spending, data usage, voice minutes, roaming days and top-ups, excluded customer and account numbers, and standardized the features so different units would not distort distances.
2. I compared KMeans with 2 to 8 groups and two scaling options. Four standardized groups had the best silhouette (0.5457). Five other random seeds gave the same grouping, but this does not prove a match with the hidden customer types.
3. Group 0: 300 budget customers with low spending and usage.
4. Group 1: 610 customers who make many calls and use a lot of voice minutes.
5. Group 2: 387 roaming users with noticeably more roaming days.
6. Group 3: 703 active internet users with high data usage.
7. To find suspicious records, I used Huber regression to predict spending from usage, with five folds so each record was checked by a model that had not trained on it. I selected the 40 largest absolute differences between actual and expected bills.
8. The selected differences were at least 2,644 tenge, compared with at most 827 for the other records. These records need checking, but the errors are not confirmed.

## Part C - Support message topics

1. I removed system reference endings such as Ref KZ-... so the classifier would use the message content.
2. I converted the text into TF-IDF features using single words and pairs of words.
3. I compared models using grouped 3-fold cross-validation on the development data and selected LinearSVC(C=0.5).
4. When splitting the data, I kept identical cleaned messages together so copies could not appear in both training and validation sets.
5. On 328 held-out messages that were not used for model selection, I obtained macro-F1 = 0.8458. This metric gives equal weight to each of the four topics.
6. Important terms included account: registered, by mistake (registration); billing: payment, month, fee (payments); device: router, sim, modem (equipment); network: signal, dropping, cannot reach (connection problems).
7. General words such as to and my, as well as template phrases, also received high weights.
8. This means the model partly depends on wording, so its performance may change on messages phrased differently.
