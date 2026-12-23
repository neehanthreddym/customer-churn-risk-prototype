# Methodology

Technical write-up for the churn-risk scoring prototype. Sections marked **(done)** describe work completed and measured in Day 1 ([reports/day1_data_audit_eda.md](../reports/day1_data_audit_eda.md)) or Day 2 ([reports/day2_baseline_results.md](../reports/day2_baseline_results.md)); sections marked **(planned)** describe the design for later days and contain **no results**. Section 6 is partly done.

> **Public data, not company data.** UCI *Iranian Churn* (dataset 563, DOI [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z), CC BY 4.0 per the UCI dataset page).

## 1. Prediction task and target definition (done)

- **Unit of analysis:** one row per customer (3,150 rows). There is no customer ID.
- **Task:** binary classification, producing a probability of churn used to *rank* customers.
- **Target:** `Churn` = 1 if the customer had churned at **month 12**, else 0. Prevalence: 495 / 3,150 = 15.7%.
- **Features:** 13 columns aggregated over **months 1–9** (per UCI): `Call Failure`, `Complains`, `Subscription Length`, `Charge Amount`, `Seconds of Use`, `Frequency of use`, `Frequency of SMS`, `Distinct Called Numbers`, `Age Group`, `Tariff Plan`, `Status`, `Age`, `Customer Value`.
- **Output:** a calibrated probability, then a ranked list. The decision it supports is whom a retention team contacts first within a capacity limit.

## 2. Point-in-time correctness and the planning gap

The intended scoring moment is the **end of month 9**. Every model input must be knowable then, and the label is observed three months later (month 12). That three-month **planning gap** is deliberate: it is the lead time in which outreach could act, and it prevents the model from being rewarded for detecting customers who have effectively already left.

What the data does and does not guarantee:

- UCI states that all attributes except the label are aggregates of the first 9 months. We take this as documented but **unverified**.
- Three fields are not guaranteed to stop at month 9 in practice: `Status` (recording time and definition unknown), `Subscription Length` (unclear whether measured at month 9 or 12), and `Customer Value` (unknown formula and window).
- There are no timestamps, so point-in-time correctness cannot be checked row by row. The controls in §3 are therefore conservative by design.

With real company data the standard approach is a feature store or snapshot table keyed by (customer, as-of date), with the label joined from a later snapshot, so that point-in-time correctness is enforced by construction.

## 3. Data-quality and leakage audit decisions (done)

| Finding (measured) | Decision |
|---|---|
| 0 missing values | No imputation needed; keep a missing-value check in the pipeline for future data |
| 300 exact duplicate rows (9.5%); 2,850 unique | Deduplicate before splitting (§4) |
| 14 duplicated feature vectors with conflicting labels | Explicit rule required (§4) |
| `Age` has 5 distinct values, a one-to-one recode of `Age Group` | Exclude `Age` |
| `Customer Value`: R² = 0.99 from other columns (random forest, 5-fold CV); no change in exploratory AUC when removed; formula unknown | Exclude from primary model |
| `Status`: churn 5.3% (active) vs 47.3% (non-active); single-feature ROC-AUC 0.796; "non-active ⇒ churn" is 83.0% accurate vs 84.3% for always predicting no churn; timing unknown | Exclude from primary model; sensitivity variant only |
| `Charge Amount` reaches 10 (7 rows); documentation says 0–9 | Keep as ordinal; flag for confirmation |
| 154 rows with 0 seconds of use; 120 rows with more distinct numbers than calls | Retain; inactivity is signal (52.6% churn in the zero-use group), definitions unclear |

`Status` is **not** excluded because it was shown to be a leak. The data show a strong, non-deterministic relationship, and the unresolved question is timing. Exclusion is the conservative default; the sensitivity variant quantifies what that costs.

**Exploratory signal strength.** A quick leakage probe (5-fold stratified CV, seed 42, no tuning, full data including duplicates) gave random-forest ROC-AUC of about 0.98. This is **exploratory and potentially optimistic**. It was computed before deduplication and before removing the leakage fields, and it is not a model result. Day 3 remeasures it under the final protocol.

## 4. Duplicate and conflicting-label handling, and group-aware splitting (done, Day 2)

**Why it matters.** If identical rows land on both sides of a split, the model is scored on examples it has effectively memorised. In the Day 1 probe the measured inflation from duplicates was small (about 0.001 AUC for logistic regression, 0.003 for random forest), but the protocol does not depend on that.

**Implemented in `src/splits.py` (measured, seed 42).** Removing the 300 exact duplicates leaves 2,850 rows with 446 churners (15.65%). The group key is the identical primary-feature vector (10 raw features): 2,826 groups, of which 23 have more than one row and 22 have conflicting labels (14 conflicting vectors on all 13 raw features, as in Day 1). The primary key is coarser than the 13-feature key, so it also protects the `Status` sensitivity variant. Conflicting rows are kept. A two-stage `StratifiedGroupKFold` gives train 1,710 rows / 268 churners, validation 570 / 89, test 570 / 89. Tests assert there is no group overlap between splits and none across CV folds. The test split has been assigned and saved (`data/processed/split_assignments.csv`) but **not scored**.

**Protocol**
1. **Remove exact duplicate rows** (all 14 columns identical, including the label) before the primary train/validation/test split. Report the deduplicated row count and churn rate (Day 1 reference: 2,850 rows, 446 churners, 15.65%; Day 2 recomputes).
2. **Conflicting-label feature vectors** (identical features, different labels; 14 such vectors in Day 1) are not resolved by exact-row dedup. Options: keep all rows, or drop them, or keep one with the majority label. The choice and its effect on metrics are recorded; the default is to keep them (they are genuine label noise the model must live with) but **place every copy of a feature vector in the same split**.
3. **Group-aware splitting.** Define a group key as a hash of the feature vector. Use stratified group splitting (e.g. `StratifiedGroupKFold`) so no feature vector spans train and validation/test.
4. **Test set** is created once, held out, and evaluated once at the end.

Without customer IDs, grouping by feature vector is the best available proxy for "same customer"; it cannot detect near-duplicates.

## 5. Feature treatment (done, Day 2)

| Variable | Type | Treatment |
|---|---|---|
| `Charge Amount` | Ordinal band (0 lowest … 10) | Keep as ordered integer; do not treat as currency. Optionally collapse sparse high bands (rows with ≥ 5 have very few churners) |
| `Age Group` | Ordinal band (1 younger … 5 older) | Keep as ordered integer; very small churner counts in groups 1 and 5 make estimates unstable |
| `Tariff Plan` | Binary categorical (1 pay-as-you-go, 2 contractual) | Recode to 0/1 flag |
| `Complains` | Binary | Keep 0/1 |
| `Status` | Binary | Excluded from primary; 0/1 flag in the sensitivity variant |
| `Call Failure`, `Subscription Length` | Count / tenure | Numeric; scale for linear models |
| `Seconds of Use`, `Frequency of use`, `Frequency of SMS`, `Distinct Called Numbers` | Skewed non-negative counts | `log1p` or rank transform for linear models; trees need none. Keep outliers (not removed in Day 1) |
| `Age`, `Customer Value` | Excluded | See §3 |

All fitted transforms (imputers, encoders, scalers) live **inside** the scikit-learn pipeline and are fitted on training data or training folds only (`src/features.py`; a test checks that the scaler statistics come from the training split).

**Engineered features (Day 2).** Five row-wise, stateless features built only from the same customer's month 1–9 columns: `avg_call_seconds`, `call_failure_rate`, `sms_to_call_ratio`, `distinct_numbers_per_call` and the binary `no_voice_usage`. None uses the target, a cross-row statistic, or `Status`, `Customer Value` or `Age`; denominators are guarded or smoothed so no NaN or infinity is produced. They inherit the unverified assumption that all inputs stop at month 9.

## 6. Model development and validation design (baselines done, tuning planned)

- **Baselines (done, Day 2):** majority-class reference, logistic regression, random forest and gradient boosting (`HistGradientBoostingClassifier`), all with fixed, untuned settings and `class_weight='balanced'`, in a primary variant and a labeled `Status` sensitivity variant.
- **Measured on validation, primary variant** (PR-AUC / ROC-AUC; chance PR-AUC 0.156): logistic regression 0.661 / 0.896, random forest 0.848 / 0.964, gradient boosting 0.912 / 0.979. Gradient boosting is the leading baseline; the ranking is indicative pending repeated CV. Validation was scored once per model and nothing was changed after viewing it.
- **Planned (Day 3):** modest, documented hyperparameter search inside the CV loop.
- **Validation:** Day 2 ran one 5-fold stratified group CV on the training split plus one validation read. Planned: repeated stratified group k-fold, reporting mean and spread across folds, not a single split. Because there is no time variable, results are an *in-distribution* estimate and are labelled as such.
- **Metrics:** ROC-AUC, PR-AUC (headline), precision, recall, F1, confusion matrix at the chosen threshold, Brier score. Compare against the majority-class baseline (84.3% accuracy) to make clear accuracy is not informative.
- **Variants:** primary (no `Status`, `Customer Value`, `Age`) versus sensitivity (adds `Status`), reported side by side and clearly labeled.
- **Reproducibility:** fixed seeds, pinned versions once the environment is frozen, deterministic data fetch.

## 7. Calibration and decision-threshold methodology (planned)

*Status after Day 2:* the baselines use `class_weight='balanced'`, so their probabilities are **not calibrated**, and the 0.5 threshold used for precision, recall, F1 and confusion matrices is a **placeholder** for model comparison only. Neither has been addressed yet.

**Calibration.** Plot reliability curves and compute the Brier score on out-of-fold predictions. If miscalibrated, fit Platt scaling or isotonic regression on data not used for model fitting (nested within CV), and re-check. Class weighting for imbalance distorts probabilities, so calibration is evaluated after any such adjustment.

**Threshold.** The operating point is derived from two explicit inputs, neither of which this repository invents:

1. **Cost of errors:** cost of a missed churner (false negative) versus cost of an unnecessary outreach (false positive). With cost ratio *c = C_FN / C_FP* and calibrated probabilities, the cost-minimising threshold is *p\* = 1 / (1 + c)*.
2. **Review capacity:** the number of customers the retention team can contact. This sets a top-*k* cut, and the report shows precision and recall at that *k*.

Both are presented as a table across a range of cost ratios and capacities, so the decision-maker can choose; the default 0.5 is never assumed. The threshold is selected on validation data and its performance reported once on the test set.

## 8. Error analysis plan (planned)

- Break down false negatives and false positives by segment: `Complains`, `Tariff Plan`, `Charge Amount` band, `Age Group`, usage quartile, zero-usage flag.
- Inspect the 14 conflicting-label vectors and other irreducible-noise cases to estimate the performance ceiling.
- Check calibration within segments, and compare primary versus sensitivity variant errors to see what `Status` adds.
- Check small-segment instability (e.g. Age Group 1 and 5) with confidence intervals (bootstrap) before drawing conclusions.
- Record findings as hypotheses; none imply causality.

## 9. Deployment and monitoring considerations (planned)

**Serving.** A small FastAPI service wrapping the fitted pipeline: a typed request schema (pydantic) validating ranges and categories, a versioned model artifact, and a response with the score and model version. This is a prototype service, not a production deployment.

**Input data-quality checks** (reject or flag): missing or non-numeric values; `Complains`, `Tariff Plan` outside {0,1}/{1,2}; `Age Group` outside 1–5; negative counts; `Charge Amount` outside the range seen in training; implausible values (e.g. distinct numbers greater than calls beyond the rate seen in training).

**Drift monitoring** (once real scoring exists):
- Population Stability Index or KS test per feature against the training distribution.
- Score distribution and positive-rate drift.
- Missing-rate and schema checks.
- When labels arrive (at the 12-month horizon), track PR-AUC, calibration and precision at top-*k* on matured cohorts; because labels lag by design, drift in inputs is the earlier warning.
- Define retraining triggers and an owner before launch.

**Governance.** Document intended use and exclusions in a model card; log model version with every score; keep a human in the loop for any customer-facing action.

## 10. Limitations and what would change with real company data

**Limitations of this prototype**
- Single, anonymised, public snapshot from one telecom; findings do not generalise.
- No timestamps (no temporal validation, no seasonality) and no customer IDs (no true grouping, no repeated-customer view).
- Duplicates and conflicting-label rows of unknown origin.
- Undocumented `Status` timing and `Customer Value` formula.
- Strong exploratory signal that may be optimistic; unverified until remeasured under the final protocol.
- Observational data: the score is predictive, not causal. It cannot say which retention action works; that needs an experiment (e.g. a randomised holdout or uplift modelling).

**What would change with real company data**
- Build features from event/billing tables with an as-of date, enforcing point-in-time correctness and a real planning gap.
- Use customer IDs for grouping and a **time-based split** (train on earlier cohorts, validate on later ones).
- Define churn explicitly (voluntary vs involuntary, inactivity window) with the business.
- Take error costs and capacity from the retention team, and measure business impact through a controlled pilot rather than assuming it.
- Add privacy, access control and retention policies, and a formal model-risk review.
