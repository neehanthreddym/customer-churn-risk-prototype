# Day 2 — Preprocessing, Feature Engineering and Baseline Models

> **Public data, not company data** (UCI *Iranian Churn*, dataset 563, DOI [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z), CC BY 4.0 per the UCI page). Supervisor-approved internal training prototype. All numbers are produced by `src/train_baselines.py`; the machine-readable table is `reports/day2_experiments.csv`.

## 1. Reproduce

```bash
source .venv/bin/activate
python src/train_baselines.py   # split + CV + validation; writes this report and the CSV
pytest -q
```

Seed 42. pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0. Decision threshold for precision/recall/F1/confusion matrices is a fixed 0.5; it is **not** tuned (Day 3 selects thresholds by error cost and review capacity).

## 2. Data and split

- Raw rows: **3,150**. After removing exact duplicate rows (all 14 columns incl. target): **2,850** rows, **446** churners, churn rate **15.6%** (15.65%). Removed: 300. Day 1 reference (2,850 rows, 15.6%) is reproduced.
- **Group key = identical primary-feature vector** (the 10 primary raw features). Groups: 2,826; groups with more than one row: 23 (47 rows); groups with **conflicting labels**: 22. Over all 13 raw features: 2,836 groups, 14 conflicting-label vectors (Day 1 reported 14). Conflicting rows are **kept**; each group lands in exactly one split/fold. The primary key is coarser than the 13-feature key (it ignores `Status`, `Customer Value`, `Age`), so it merges rows that differ only in those fields and therefore finds more conflicting groups (22 vs 14); this is the key the splits use.
- Split: two-stage `StratifiedGroupKFold` (seed 42), ≈60/20/20, stratified on `Churn`, grouped by feature vector. No time-based split (no timestamps). Assertions in the script verify zero group overlap between train/val/test and between CV folds.

| split | rows | churners | churn_rate | groups |
|---|---|---|---|---|
| train | 1710 | 268 | 15.67% | 1695 |
| val | 570 | 89 | 15.61% | 566 |
| test | 570 | 89 | 15.61% | 565 |

Assignments are saved in `data/processed/split_assignments.csv`. **The test split is never scored on Day 2.** Group-level stratification is approximate, hence the small differences in churn rate between splits.

Training CV folds (5-fold stratified group CV): fold 1: train 1367, held-out 343 (54 churners); fold 2: train 1368, held-out 342 (54 churners); fold 3: train 1367, held-out 343 (54 churners); fold 4: train 1369, held-out 341 (53 churners); fold 5: train 1369, held-out 341 (53 churners).

## 3. Features

- **Primary raw features (10):** `Call Failure`, `Complains`, `Subscription Length`, `Charge Amount`, `Seconds of Use`, `Frequency of use`, `Frequency of SMS`, `Distinct Called Numbers`, `Age Group`, `Tariff Plan`.
- **Excluded from primary:** `Status` (timing/definition unknown; sensitivity variant only), `Customer Value` (unknown formula; reconstructable from other columns, R² = 0.99 in Day 1), `Age` (one-to-one recode of `Age Group`).
- **Treatment:** `Charge Amount`, `Age Group` = ordinal bands kept as ordered integers (not currency / not one-hot); `Tariff Plan`, `Complains` = categorical/binary (one-hot, drop-if-binary); skewed usage counts → median-impute, `log1p`, then standardise (logistic regression only; trees skip scaling).
- **Engineered features** (row-wise, stateless, built only from the same customer's month 1–9 columns; none touches the target, cross-row statistics, or any excluded field):

| Feature | Definition | Why leakage-safe |
|---|---|---|
| `avg_call_seconds` | Seconds of Use / Frequency of use (0 if no calls) | Ratio of two month 1–9 aggregates of one customer |
| `call_failure_rate` | Call Failure / (Frequency of use + 1) | Same; +1 avoids division by zero |
| `sms_to_call_ratio` | Frequency of SMS / (Frequency of use + 1) | Same |
| `distinct_numbers_per_call` | Distinct Called Numbers / (Frequency of use + 1) | Same; Day 1 found 120 rows where distinct numbers exceed calls, so values above 1 occur |
| `no_voice_usage` | 1 if Seconds of Use = 0 | Threshold on one month 1–9 column; Day 1 found 0 rows with 0 seconds but calls > 0 |

All fitted steps (imputers, one-hot encoder, scalers) sit inside the scikit-learn `Pipeline`, so they are fitted on training data only: on the training split for validation scoring, and on training folds only inside CV. The raw data has no missing values; imputers are present as a guard for future data and are no-ops here.

## 4. Models

Fixed, untuned baseline settings (hyperparameter tuning is Day 3). `class_weight='balanced'` is used for the three real models to counter the minority class; this shifts predicted probabilities, so they are **not calibrated** (calibration is Day 3).

| Model | Settings |
|---|---|
| Majority-class (prior) reference | `{"strategy": "prior"}` |
| Logistic regression | `{"alpha": 1.0, "class_weight": "balanced", "fit_intercept": true, "l1_ratio": 0.0, "max_iter": 2000, "random_state": 42, "solver": "auto"}` |
| Random forest | `{"bootstrap": true, "ccp_alpha": 0.0, "class_weight": "balanced", "criterion": "gini", "min_impurity_decrease": 0.0, "min_samples_leaf": 5, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 300, "oob_score": false, "random_state": 42}` |
| Gradient boosting (HistGradientBoosting) | `{"class_weight": "balanced", "early_stopping": false, "l2_regularization": 1.0, "learning_rate": 0.1, "loss": "log_loss", "max_iter": 200, "max_leaf_nodes": 15, "min_samples_leaf": 20, "random_state": 42}` |

## 5. Metric note: why PR-AUC

Churn is the minority class (15.6% of deduplicated rows). Accuracy is uninformative (always predicting no churn is ~84.4% accurate). ROC-AUC can look good while precision on the minority class is poor. **PR-AUC (average precision) is the headline metric**; its chance level equals the positive rate (15.6% on validation, 15.7% on train), so it must be read against that number, not against 0.5. Precision, recall, F1 and confusion matrices use a fixed threshold of 0.5.

## 6. Results — validation split (scored once)

n = 570, churners = 89 (15.6%); chance-level PR-AUC = 0.156.

| variant | model | roc_auc | pr_auc | precision | recall | f1 |
|---|---|---|---|---|---|---|
| primary | Majority-class (prior) reference | 0.500 | 0.156 | 0.000 | 0.000 | 0.000 |
| primary | Logistic regression | 0.896 | 0.661 | 0.456 | 0.753 | 0.568 |
| primary | Random forest | 0.964 | 0.848 | 0.650 | 0.854 | 0.738 |
| primary | Gradient boosting (HistGradientBoosting) | 0.979 | 0.912 | 0.847 | 0.809 | 0.828 |
| sensitivity (+Status) | Majority-class (prior) reference | 0.500 | 0.156 | 0.000 | 0.000 | 0.000 |
| sensitivity (+Status) | Logistic regression | 0.906 | 0.645 | 0.479 | 0.787 | 0.596 |
| sensitivity (+Status) | Random forest | 0.973 | 0.886 | 0.736 | 0.910 | 0.814 |
| sensitivity (+Status) | Gradient boosting (HistGradientBoosting) | 0.982 | 0.926 | 0.864 | 0.854 | 0.859 |

## 7. Results — 5-fold stratified group CV on the training split (mean ± std over folds)

n = 1710; chance-level PR-AUC = 0.157.

| variant | model | roc_auc | pr_auc | precision | recall | f1 |
|---|---|---|---|---|---|---|
| primary | Majority-class (prior) reference | 0.500 ± 0.000 | 0.157 ± 0.001 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| primary | Logistic regression | 0.935 ± 0.017 | 0.787 ± 0.045 | 0.520 ± 0.031 | 0.831 ± 0.088 | 0.639 ± 0.042 |
| primary | Random forest | 0.977 ± 0.012 | 0.894 ± 0.040 | 0.717 ± 0.032 | 0.903 ± 0.054 | 0.798 ± 0.034 |
| primary | Gradient boosting (HistGradientBoosting) | 0.984 ± 0.010 | 0.935 ± 0.024 | 0.862 ± 0.040 | 0.851 ± 0.034 | 0.855 ± 0.028 |
| sensitivity (+Status) | Majority-class (prior) reference | 0.500 ± 0.000 | 0.157 ± 0.001 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| sensitivity (+Status) | Logistic regression | 0.944 ± 0.016 | 0.796 ± 0.051 | 0.540 ± 0.015 | 0.865 ± 0.065 | 0.664 ± 0.019 |
| sensitivity (+Status) | Random forest | 0.981 ± 0.013 | 0.917 ± 0.047 | 0.750 ± 0.045 | 0.921 ± 0.065 | 0.827 ± 0.052 |
| sensitivity (+Status) | Gradient boosting (HistGradientBoosting) | 0.986 ± 0.009 | 0.946 ± 0.027 | 0.874 ± 0.043 | 0.850 ± 0.049 | 0.862 ± 0.042 |

## 8. Confusion matrices (threshold 0.5; rows = actual, columns = predicted)

Validation (one fit on the full training split). CV matrices are summed over the 5 held-out folds of the training split.

**Validation**

| variant | model | TN | FP | FN | TP |
|---|---|---|---|---|---|
| primary | Majority-class (prior) reference | 481 | 0 | 89 | 0 |
| primary | Logistic regression | 401 | 80 | 22 | 67 |
| primary | Random forest | 440 | 41 | 13 | 76 |
| primary | Gradient boosting (HistGradientBoosting) | 468 | 13 | 17 | 72 |
| sensitivity (+Status) | Majority-class (prior) reference | 481 | 0 | 89 | 0 |
| sensitivity (+Status) | Logistic regression | 405 | 76 | 19 | 70 |
| sensitivity (+Status) | Random forest | 452 | 29 | 8 | 81 |
| sensitivity (+Status) | Gradient boosting (HistGradientBoosting) | 469 | 12 | 13 | 76 |

**CV (summed out-of-fold)**

| variant | model | TN | FP | FN | TP |
|---|---|---|---|---|---|
| primary | Majority-class (prior) reference | 1442 | 0 | 268 | 0 |
| primary | Logistic regression | 1236 | 206 | 45 | 223 |
| primary | Random forest | 1346 | 96 | 26 | 242 |
| primary | Gradient boosting (HistGradientBoosting) | 1405 | 37 | 40 | 228 |
| sensitivity (+Status) | Majority-class (prior) reference | 1442 | 0 | 268 | 0 |
| sensitivity (+Status) | Logistic regression | 1244 | 198 | 36 | 232 |
| sensitivity (+Status) | Random forest | 1360 | 82 | 21 | 247 |
| sensitivity (+Status) | Gradient boosting (HistGradientBoosting) | 1409 | 33 | 40 | 228 |

## 9. Reading the results

- **Best primary model on validation by PR-AUC:** Gradient boosting (HistGradientBoosting) (0.912 vs chance 0.156; ROC-AUC 0.979). Validation PR-AUC by model (primary): Logistic regression 0.661, Random forest 0.848, Gradient boosting (HistGradientBoosting) 0.912.
- **Majority-class reference** (primary): ROC-AUC 0.500, PR-AUC 0.156, recall 0.000.
- **Remeasured random forest (after deduplication, leakage-field removal, group-aware split):** CV ROC-AUC 0.977 ± 0.012, validation ROC-AUC 0.964. The Day 1 exploratory figure was 0.984 (all 13 features, duplicates retained, random stratified CV, a different protocol). The exploratory number was **not** a model result, and this remeasurement is the figure to cite for the primary configuration. It is still very high: removing `Status`, `Customer Value` and `Age` and deduplicating did not bring it down much, so the strong separation comes from the remaining features (Day 1 §6: e.g. 0 churners among top-quartile-usage customers, 83.0% churn among complainers), not from the excluded fields. That is signal in this dataset, not proof of absence of other leakage, and it is an in-distribution estimate with no time-based validation. No model or setting was changed after viewing validation results.
- **Sensitivity variant (adds `Status`) vs primary:** Logistic regression: val PR-AUC 0.661 → 0.645, val ROC-AUC 0.896 → 0.906; Random forest: val PR-AUC 0.848 → 0.886, val ROC-AUC 0.964 → 0.973; Gradient boosting (HistGradientBoosting): val PR-AUC 0.912 → 0.926, val ROC-AUC 0.979 → 0.982. Differences of this size on a validation split with this few churners are within what split noise could produce; compare with the CV standard deviations in §7 before reading anything into them.
- **CV vs validation PR-AUC (primary):** Logistic regression 0.787 vs 0.661; Random forest 0.894 vs 0.848; Gradient boosting (HistGradientBoosting) 0.935 vs 0.912. Validation is below the CV mean for every model; the gap exceeds the CV fold standard deviation for Logistic regression, Random forest. With one validation split of this size, treat the model ranking as indicative only; Day 3 repeats CV before choosing.

## 10. Limitations

- **Excluded leakage-risk fields.** `Status`, `Customer Value` and `Age` are absent from the primary model by design (Day 1). The sensitivity variant adds back only `Status`, and is labeled as such everywhere. Excluding `Status` is a conservative choice pending confirmation of when it was recorded, not proof of a leak.
- **No timestamps, no customer IDs.** A time-based split is impossible, so every number is an in-distribution estimate, not a forward-in-time one. Identical feature vectors are grouped as the best available proxy for “same customer”; near-duplicates are not detected.
- **Conflicting labels.** Identical feature vectors with different labels are retained as genuine label noise (see §2 for counts), which caps attainable performance.
- **Small positive counts.** Validation has 570 rows and 89 churners (training: 268); metrics have non-trivial sampling error. Group-stratified splits are approximately, not exactly, stratified.
- **Untuned, uncalibrated, fixed-threshold.** Baselines use default-style hyperparameters, `class_weight='balanced'` distorts probabilities, and the 0.5 threshold is arbitrary. None of this is a final model.
- **Test set untouched.** Final evaluation is deferred to Day 3, after model and threshold choices are frozen on train/validation only.
- **Public data, single telecom, observational.** Results do not transfer to any company's customers and carry no causal interpretation. The unverified assumption that every feature stops at month 9 (UCI documentation) still applies.

## 11. Handed to Day 3

Hyperparameter tuning inside group-aware CV, probability calibration, threshold selection by error cost and review capacity, error analysis by segment, a single final evaluation on the held-out test split, and a decision on whether the `Status` sensitivity variant should inform any reporting.
