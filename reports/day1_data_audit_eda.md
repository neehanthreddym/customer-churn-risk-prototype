# Day 1 — Data Audit & EDA: Customer Churn-Risk Prototype

> **Public data, not company data.** UCI Machine Learning Repository, *Iranian Churn* (dataset 563), DOI [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z). License: the UCI dataset page lists CC BY 4.0; the ucimlrepo metadata `license` field was empty. Used for a supervisor-approved internal training prototype. All numbers below were computed by `src/eda.py` from `data/raw/iranian_churn_raw.csv`.

## 1. Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/fetch_data.py   # fetch_ucirepo(id=563) -> data/raw/ (untouched)
python src/eda.py          # regenerates this report + reports/figures/*.png
pip install -r requirements-dev.txt && pytest -q   # data sanity tests
```

Fixed seed `42`; library versions are those installed from `requirements.txt` at run time (pandas 3.1.2, numpy 2.5.5).

## 2. Shape, target, and churn rate

- **Rows × columns:** 3,150 × 14 (13 features + 1 target `Churn`). One row per customer; **no customer ID and no timestamp column** is provided.
- **Target:** `Churn` (1 = churned, 0 = not churned), the customer's state at **month 12**. Per the UCI documentation, all features are aggregated over **months 1–9**, leaving a 3-month planning gap.
- **Churn rate:** 495 churners / 3,150 = **15.7%** (non-churn 2,655, 84.3%). Imbalance ≈ 5.4:1. A majority-class predictor scores 84.3% accuracy, so accuracy is not a useful metric; use ROC-AUC / PR-AUC / recall at a fixed review budget.

## 3. Data types, missing values, duplicates

- **dtypes:** 13 × int64, 1 × float64. Everything is numeric; only `Customer Value` is non-integer.
- **Missing values:** 0 across all cells.
- **Exact duplicate rows:** 300 extra copies (9.5% of rows); 465 rows are members of a duplicated group. Duplicated feature vectors with conflicting labels: 14. With no customer ID we cannot tell whether these are one customer repeated or different customers with identical aggregates. Left in place, they can land on both sides of a random split and inflate validation scores (see §8 for the measured effect).
- Raw column names contain doubled spaces (e.g. `Call  Failure`); `src/data.py` normalises them in memory only. The raw file is unchanged.

## 4. Numeric distributions and outliers

| column | min | p25 | median | p75 | p99 | max | mean | std | skew | IQR outliers (low/high) | outlier % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Call Failure | 0 | 1 | 6 | 12 | 30 | 36 | 7.628 | 7.264 | 1.09 | 0/47 | 1.5 |
| Subscription Length | 3 | 30 | 35 | 38 | 45 | 47 | 32.54 | 8.573 | -1.3 | 282/0 | 9 |
| Seconds of Use | 0 | 1391 | 2990 | 6478 | 1.613e+04 | 1.709e+04 | 4472 | 4198 | 1.322 | 0/200 | 6.3 |
| Frequency of use | 0 | 27 | 54 | 95 | 238.5 | 255 | 69.46 | 57.41 | 1.144 | 0/129 | 4.1 |
| Frequency of SMS | 0 | 6 | 21 | 87 | 483 | 522 | 73.17 | 112.2 | 1.974 | 0/368 | 11.7 |
| Distinct Called Numbers | 0 | 10 | 21 | 34 | 80 | 97 | 23.51 | 17.22 | 1.029 | 0/77 | 2.4 |
| Customer Value | 0 | 113.8 | 228.5 | 788.4 | 2060 | 2165 | 471 | 517 | 1.427 | 0/116 | 3.7 |
| Age | 15 | 25 | 30 | 30 | 55 | 55 | 31 | 8.831 | 1.248 | 123/565 | 21.8 |
| Charge Amount | 0 | 0 | 0 | 1 | 8 | 10 | 0.943 | 1.521 | 2.585 | 0/370 | 11.7 |

Outliers use the 1.5×IQR rule on the full data. They are **not** removed in Day 1; usage-type columns are heavily right-skewed (see skew column), so log/rank transforms or tree models are preferable to deleting tails.

![distributions](figures/numeric_distributions.png)

## 5. Categorical / ordinal cardinality and treatment

| column | unique | min | max |
|---|---|---|---|
| Call Failure | 37 | 0 | 36 |
| Complains | 2 | 0 | 1 |
| Subscription Length | 45 | 3 | 47 |
| Charge Amount | 11 | 0 | 10 |
| Seconds of Use | 1756 | 0 | 1.709e+04 |
| Frequency of use | 242 | 0 | 255 |
| Frequency of SMS | 405 | 0 | 522 |
| Distinct Called Numbers | 92 | 0 | 97 |
| Age Group | 5 | 1 | 5 |
| Tariff Plan | 2 | 1 | 2 |
| Status | 2 | 1 | 2 |
| Age | 5 | 15 | 55 |
| Customer Value | 2654 | 0 | 2165 |
| Churn | 2 | 0 | 1 |

| Column | Treatment | Evidence |
|---|---|---|
| Charge Amount | **Ordinal band** (not a currency amount) | 11 distinct values, min 0, max **10**. The UCI description says 0–9; the data reaches 10 (7 rows). Documentation/data mismatch to confirm. |
| Age Group | **Ordinal band** (1 younger → 5 older) | 5 levels |
| Tariff Plan | **Categorical/binary** (1 = pay-as-you-go, 2 = contractual) | 2 levels; not an ordering |
| Complains | **Binary** (0/1) | 2 levels |
| Status | **Binary** (1 active, 2 non-active) | 2 levels |
| Age | numeric in name only | **5 distinct values** ([15, 25, 30, 45, 55]); each Age Group maps to exactly one Age (group 1 → 15; group 2 → 25; group 3 → 30; group 4 → 45; group 5 → 55). `Age` is a **pure recode of `Age Group`** → redundant, not an independent signal. |

## 6. Churn rate by segment

Overall churn = 15.7%. Small segments (n < 100) are noisy; do not over-read them.

**Status**

| Status | customers | churners | churn_rate |
|---|---|---|---|
| 1 | 2368 | 125 | 5.28% |
| 2 | 782 | 370 | 47.31% |

**Complains**

| Complains | customers | churners | churn_rate |
|---|---|---|---|
| 0 | 2909 | 295 | 10.14% |
| 1 | 241 | 200 | 82.99% |

**Tariff Plan**

| Tariff Plan | customers | churners | churn_rate |
|---|---|---|---|
| 1 | 2905 | 489 | 16.83% |
| 2 | 245 | 6 | 2.45% |

**Age Group**

| Age Group | customers | churners | churn_rate |
|---|---|---|---|
| 1 | 123 | 0 | 0.0% |
| 2 | 1037 | 184 | 17.74% |
| 3 | 1425 | 230 | 16.14% |
| 4 | 395 | 79 | 20.0% |
| 5 | 170 | 2 | 1.18% |

**Charge Amount**

| Charge Amount | customers | churners | churn_rate |
|---|---|---|---|
| 0 | 1768 | 421 | 23.81% |
| 1 | 617 | 43 | 6.97% |
| 2 | 395 | 23 | 5.82% |
| 3 | 199 | 7 | 3.52% |
| 4 | 76 | 1 | 1.32% |
| 5 | 30 | 0 | 0.0% |
| 6 | 11 | 0 | 0.0% |
| 7 | 14 | 0 | 0.0% |
| 8 | 19 | 0 | 0.0% |
| 9 | 14 | 0 | 0.0% |
| 10 | 7 | 0 | 0.0% |

**Charge Amount band**

| Charge Amount band | customers | churners | churn_rate |
|---|---|---|---|
| 0 | 1768 | 421 | 23.81% |
| 1 | 617 | 43 | 6.97% |
| 2-3 | 594 | 30 | 5.05% |
| 4-10 | 171 | 1 | 0.58% |

**Subscription Length (tertile)**

| Subscription Length (tertile) | customers | churners | churn_rate |
|---|---|---|---|
| (2.999, 32.0] | 1092 | 156 | 14.29% |
| (32.0, 37.0] | 1086 | 222 | 20.44% |
| (37.0, 47.0] | 972 | 117 | 12.04% |

**Seconds of Use (quartile)**

| Seconds of Use (quartile) | customers | churners | churn_rate |
|---|---|---|---|
| (-0.001, 1391.25] | 788 | 281 | 35.66% |
| (1391.25, 2990.0] | 788 | 145 | 18.4% |
| (2990.0, 6478.25] | 786 | 69 | 8.78% |
| (6478.25, 17090.0] | 788 | 0 | 0.0% |

**Zero seconds of use**

| Zero seconds of use | customers | churners | churn_rate |
|---|---|---|---|
| no | 2996 | 414 | 13.82% |
| yes | 154 | 81 | 52.6% |

**Complains x Status**

| Complains x Status | customers | churners | churn_rate |
|---|---|---|---|
| 0 / 1 | 2285 | 66 | 2.89% |
| 0 / 2 | 624 | 229 | 36.7% |
| 1 / 1 | 83 | 59 | 71.08% |
| 1 / 2 | 158 | 141 | 89.24% |

![segments](figures/churn_rate_by_segment.png)

Pearson correlation of each feature with `Churn` (ordinal/binary columns treated as integers, indicative only):

| column | Pearson r with Churn |
|---|---|
| Frequency of use | -0.303 |
| Seconds of Use | -0.299 |
| Customer Value | -0.289 |
| Distinct Called Numbers | -0.279 |
| Frequency of SMS | -0.221 |
| Charge Amount | -0.202 |
| Tariff Plan | -0.106 |
| Subscription Length | -0.033 |
| Age | -0.018 |
| Age Group | -0.015 |
| Call Failure | -0.009 |
| Status | 0.499 |
| Complains | 0.532 |

## 7. Leakage assessment

### 7a. `Status` (1 = active, 2 = non-active)

| Status | churn=0 | churn=1 |
|---|---|---|
| 1 active | 2243 | 125 |
| 2 non-active | 412 | 370 |

- Churn rate: **5.3%** among active vs **47.3%** among non-active (782 customers). Correlation with label r = 0.499; single-feature ROC-AUC = 0.796.
- 74.7% of churners are non-active, but only 47.3% of non-active customers churn; the rule “non-active ⇒ churn” is 83.0% accurate vs 84.3% for always-predict-0.
- **Measured conclusion:** `Status` does **not** nearly encode the label in this data — it is a strong but far-from-deterministic signal. The concern is therefore not an exact copy of `Churn` but **definition/timing**: the dataset does not say when `Status` was recorded or how “non-active” is defined. If it reflects the customer already being disconnected/suspended (i.e. post-decision state) it is effectively an early outcome, and it would not be available (or would be trivially ‘already churning’) at scoring time.
- **Recommendation: DROP from the primary model; keep as a labeled sensitivity variant** until the data owner confirms `Status` is a month-≤9 state known at scoring time. Rationale: the whole purpose of a churn-*risk* score is to flag customers who are still active and have not yet decided to leave; a model leaning on an activity-state flag may mostly re-identify customers who have already lapsed (hypothesis — the data cannot confirm it). UCI documents all features as month 1–9 aggregates, so `Status` may well be valid at scoring time; the drop is a conservative choice pending confirmation, not a proven leak. §8 quantifies how much predictive power is at stake.

### 7b. `Customer Value` (calculated field, formula unknown)

- Single-feature ROC-AUC (lower value ⇒ churn) = 0.786; r with label = -0.289. Mean (median) by outcome: churn=0 535.5 (268.1), churn=1 124.8 (96.8).
- Spearman with other columns: Seconds of Use 0.71, Frequency of use 0.67, Frequency of SMS 0.78, Distinct Called Numbers 0.56, Subscription Length 0.14, Charge Amount 0.39.
- Cross-validated R² for reconstructing it from other columns: ridge on log-usage = 0.58; random forest on usage + subscription length + charge band = 0.99. A non-linear function of the other columns reproduces it almost exactly, i.e. it is (nearly) a deterministic function of columns we already have — consistent with a computed field built from usage/tenure/charge, and evidence that it adds no independent information.
- 132 rows have Customer Value = 0; 132 of those also have 0 seconds of use (and 154 rows have 0 seconds in total).
- **Measured conclusion:** it behaves like a usage/revenue composite and carries almost nothing beyond its inputs (§8: dropping it changes AUC by about zero). That makes direct label leakage unlikely, since a column rebuilt almost exactly from month 1–9 features is unlikely to contain much of the month-12 outcome — but it is not proof. The formula is unknown, so we cannot rule out that it embeds post-month-9 information; we can test redundancy, not provenance.
- **Recommendation: DROP from the primary model** (unknown provenance, and redundant with the raw columns, so dropping costs ≈ nothing in §8). Revisit only if the data owner documents the formula and its time window; it may then be reused as a business-value *weight* for prioritising outreach rather than as a predictor.

## 8. Diagnostic: how much do the flagged columns matter? (not a model deliverable)

5-fold stratified CV, seed 42, class-balanced LogReg (standardised) and RandomForest (300 trees, min_samples_leaf=5). `Tariff Plan` and `Status` recoded to 0/1; ordinals left as integers. “Deduplicated” = the 2,850 unique rows. This is a leakage probe only, with no tuning and no time-based split.

| feature set | LogReg AUC (full data) | LogReg PR-AUC (full data) | RandForest AUC (full data) | RandForest PR-AUC (full data) | LogReg AUC (deduplicated) | RandForest AUC (deduplicated) |
|---|---|---|---|---|---|---|
| all 13 features | 0.933 | 0.748 | 0.984 | 0.918 | 0.932 | 0.981 |
| drop Status | 0.926 | 0.746 | 0.98 | 0.894 | 0.925 | 0.977 |
| drop Customer Value | 0.933 | 0.747 | 0.984 | 0.923 | 0.932 | 0.982 |
| drop Status + Customer Value | 0.926 | 0.746 | 0.981 | 0.898 | 0.925 | 0.978 |
| drop Status + Customer Value + Age (recode of Age Group) | 0.926 | 0.745 | 0.98 | 0.896 | 0.925 | 0.976 |

- Dropping `Status` changes RandForest ROC-AUC (full data) 0.984 → 0.980; dropping `Customer Value` changes it 0.984 → 0.984.
- Duplicates: averaged over the five feature sets, full-data AUC exceeds deduplicated AUC by 0.001 (LogReg) and 0.003 (RandForest). Measured inflation is small in this dataset, but dedup/grouping is still the safer default.
- RandForest ROC-AUC ≈ 0.98 is very high for churn. Part of the reason is visible in §6: the top Seconds-of-Use quartile has 0 churners out of 788, and `Complains`/`Status` combinations separate strongly. That is signal in the data, not proof of leakage, but treat headline scores on this dataset as optimistic.
- Interpret with care: a small AUC change after dropping a column means the information is mostly recoverable from other columns, which supports dropping; it does not prove either column is leak-free.

## 9. Data-quality issues

1. **300 exact duplicate rows (9.5%)**, no ID to resolve them (§3).
2. **`Age` is a recode of `Age Group`** (only 5 distinct ages) — redundant; false precision if treated as continuous. Its IQR-outlier share in §4 is meaningless for the same reason.
3. **`Charge Amount` reaches 10** although documentation states 0–9.
4. **Zero-usage rows:** 154 customers (4.9%) have 0 seconds of use (churn rate 52.6% vs 13.8% otherwise). Consistency: 0 rows with 0 seconds but calls > 0; 0 rows with seconds > 0 but 0 calls. Inactivity is itself a churn signal, not necessarily an error.
5. **`Distinct Called Numbers` > `Frequency of use`** in 120 rows — plausible only if the field counts more than voice calls; definition unclear.
6. **Skewed counts** with long tails (§4); some columns have IQR outliers over 10% of rows.
7. **Segment sparsity:** Age Group 1 (n=123) and 5 (n=170) and Charge Amount ≥ 5 have very few churners; rates there are unstable.
8. Documentation gaps: `Customer Value` formula, `Status` definition and timing, units of `Seconds of Use`, whether `Subscription Length` is as of month 9 or month 12.

## 10. Modeling risks

- **No time-based split is possible:** there are no timestamps, one snapshot per customer. Use stratified (ideally group-aware/deduplicated) splits and say plainly that results are not a forward-in-time estimate.
- **Window design:** features are months 1–9, label is month 12 (3-month gap). That is a reasonable ‘score at month 9, outcome at month 12’ setup, *only if* every feature really stops at month 9. Columns like `Status`, `Subscription Length` and `Customer Value` are not guaranteed to.
- **Imbalance** (15.7% positive): use PR-AUC, recall@k, calibration; avoid accuracy.
- **Complaints dominate:** `Complains` has the highest correlation with the label (§6) and is binary; check whether complaint timing precedes or follows the decision to leave (not knowable here).
- **Duplicates across folds** can inflate scores (small measured effect, §8) → dedupe or group before splitting.
- **Generalisation:** this is one Iranian telco, anonymised public data; do not read thresholds or effect sizes as applicable to any company data.
- **Ordinal vs categorical encodings:** keep `Charge Amount` / `Age Group` as ordered integers; one-hot `Tariff Plan`/`Status` as 0/1 flags.

## 11. Recommended feature decisions (Day 2 input)

| Feature | Decision | Reason |
|---|---|---|
| Status | **Drop** from primary; sensitivity variant only | Timing/definition unknown; measured strong but non-deterministic signal (§7a) |
| Customer Value | **Drop** from primary | Unknown formula; largely explained by usage columns (§7b) |
| Age | **Drop** | Pure recode of Age Group |
| Charge Amount, Age Group | Keep as ordinal | §5 |
| Tariff Plan, Complains | Keep as binary/categorical | §5 |
| Call Failure, Subscription Length, Seconds of Use, Frequency of use, Frequency of SMS, Distinct Called Numbers | Keep | Month 1–9 aggregates; log/rank transform skewed ones |

## 12. Decisions carried into Day 2

- The **primary model excludes `Status`, `Customer Value`, and `Age`**.
- **`Status` returns only in a clearly labeled sensitivity variant**, never in the primary model.
- **Exact duplicate rows will be removed before the primary train/validation/test split**, so identical rows cannot appear across splits. Day 2 will report the deduplicated row count and churn rate (for reference, this audit measured 2,850 unique rows and a 15.6% churn rate on them; Day 2 must recompute and confirm). 14 duplicated feature vectors carry conflicting labels, so the dedup rule for those groups must be stated explicitly.
- The **≈0.98 random-forest ROC-AUC is exploratory and potentially optimistic** until remeasured after deduplication and leakage-field removal.

![correlation](figures/correlation_heatmap.png)
