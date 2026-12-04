# Task 6 — Endterm Practical Task

Starter files for **Task 6** (graded, 50 points, written in class on Friday 4 December 2026) of
*Machine Learning (Python)*, MOP 3231, Narxoz University.

The task text, what to submit and the grading table are in the **Task 6** assignment in Canvas. This repository holds only
the files you start from.

## What is here

| File | What it is |
|---|---|
| `data/variant_0` … `data/variant_3` | Four versions of the data. Use only yours: your student ID modulo 4 |
| `REPORT.md` | The report template |
| `requirements.txt` | Library versions the task is checked against. You may add libraries |
| `.gitignore` | Keeps your virtual environment and notebook checkpoints out of git |

Each variant folder holds `churn_train.csv`, `churn_test.csv` (Part A), `usage.csv` (Part B), `messages_train.csv` and
`messages_test.csv` (Part C).

## Setup

You need Python 3.11, 3.12, 3.13 or 3.14.

```bash
cd lastname_ML_task_6
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Then make your own repository (you do not push to this one):

```bash
git init
git add . && git commit -m "Starter files"
```

All data in this task is synthetic: it was generated for the exam and describes no real customer or company.

## My solution: data inspection

Student ID: `S24072586`. Assigned variant: `24072586 % 4 = 2`.
All four starter folders are preserved; the code reads only `data/variant_2`.

Run from the project folder with the virtual environment activated:

```bash
python inspect_data.py
```

The script checks the table schemas, row counts, unique identifiers, train/test
identifier separation and target labels. It prints missing-value counts, class
distributions and usage feature ranges without changing the source files.

Modeling decisions to address in the next stages:

- Part A: exclude identifiers and `days_since_last_login`. The latter is measured
  at export, which is after the outcome period in training but at the snapshot in test.
- Part B: cluster behavioral features; exclude `customer_id` and `account_number`,
  and account for the different feature scales.
- Part C: remove the system reference suffix so predictions use the message content.

## Part A: churn scores

```bash
python train_churn.py
```

This creates `churn_scores.csv` (4,000 customer IDs and scores) and
`churn_metrics.json` (model comparisons, features and validation results).
The script excludes `customer_id` and `days_since_last_login` from the inputs;
`churned` is the target. Numeric features are imputed and standardized, and
categorical features are imputed and one-hot encoded inside each fitted pipeline.

With seed 42, a stratified split reserves 1,200 rows as a holdout. Three-fold
cross-validation on the other 4,800 rows compares logistic regression, two
histogram gradient boosting configurations and a random forest by precision at
10%. The selected model is evaluated once on the holdout, then refitted on all
6,000 training rows to predict the test customers. The holdout is not used to
choose the model. All outputs are written to the project root.

Selected model: histogram gradient boosting with 7 leaves; mean CV precision at
10%: 0.5146. Holdout precision at 10%: 0.5333 (64 of 120). This is a local estimate,
not a measured score on the hidden September labels.

## Part B: customer segments

```bash
python segment_customers.py
```

This creates `segments.csv` (2,000 customer IDs and integer segment labels),
`segment_profiles.csv` (group sizes and original-unit feature medians), and
`segment_metrics.json` (candidate scores and stability checks).

Only monthly spending, data usage, voice minutes, roaming days and top-up counts
are used. Customer IDs and billing account numbers are excluded. KMeans compares
2 to 8 clusters with standard scaling and log1p followed by standard scaling.
The highest silhouette selects standard scaling and 4 clusters (0.5457).
Each fit uses 30 initializations, with seed 42 for selection. Five additional
seeds give the same grouping (agreement ARI 1.0000). This agreement measures
stability, not accuracy against the hidden customer types.

Segments are numbered by increasing median monthly spending: 0 budget (300),
1 voice-heavy (610), 2 roaming (387), 3 data-heavy (703).
Source records are preserved, and every customer receives one segment.

## Part B: suspicious records

```bash
python find_unusual.py
```

This creates `unusual.csv` (one `customer_id` column and exactly 40 rows),
`unusual_diagnostics.csv` (all 2,000 records ranked with expected bills and
residuals), and `unusual_metrics.json` (method and diagnostic statistics).

A Huber regression predicts monthly spending from data usage, voice minutes,
roaming days and top-up counts. Identifiers are excluded. Five-fold cross-fitting
with seed 42 predicts each record using only the other folds; scaling is fitted
within each fold. Huber loss reduces the influence of erroneous records on the fit.
The anomaly score is the absolute billing residual divided by a common robust
residual scale (1.4826 times the median absolute deviation). The 40 highest
scores are selected; both unexpectedly high and unexpectedly low bills are checked.

Median absolute prediction error is 174.4 tenge. The smallest selected error is
2,644.0 tenge, versus 827.3 tenge for the largest unselected error. This separation
supports the review list but does not establish the true number of wrong records,
since the error labels are hidden. This script can run independently of clustering.

## Part C: support message topics

```bash
python train_topics.py
```

This creates `topics.csv` (1,200 message IDs and predicted topics),
`topic_top_terms.csv` (the 10 largest positive coefficients for each topic), and
`topic_metrics.json` (model selection, holdout results and confusion matrix).

The helpdesk reference suffix beginning with `Ref KZ-` is removed from both train
and test. Only cleaned text is used as input, with TF-IDF word unigrams and
bigrams. Identical cleaned texts are grouped after case normalization. The first
fold of a shuffled, stratified 5-fold group split (seed 42) reserves 328 messages
for evaluation; their duplicate groups never occur in the development set.

Grouped 3-fold CV on the other 1,272 messages compares logistic regression
(C=1 and 4) with LinearSVC (C=0.5, 1 and 2), fitting TF-IDF only within the training
fold. LinearSVC with C=0.5 has the best mean macro-F1 (0.8306). One evaluation on
the untouched holdout gives macro-F1 0.8458. The model is then refitted on all
1,600 labeled messages to predict the test set.

High-weight terms include registration phrases (account), payment and fee words
(billing), router/SIM/modem words (device), and signal/dropping/reach phrases
(network). Some generic words and greetings also have large coefficients, so
template dependence remains a limitation even after removing system codes.
