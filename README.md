# Customer Churn-Risk Scoring Prototype

A leakage-aware, reproducible prototype for scoring telecom customers by churn risk, built on a public dataset for internal training.

> **Public data, not company data.** All data in this repository is the public UCI *Iranian Churn* dataset. Nothing here reflects any company's customers, systems or results.

## Contents

1. [Problem statement](#problem-statement)
2. [Business context and intended use](#business-context-and-intended-use)
3. [Project status](#project-status)
4. [Dataset](#dataset)
5. [Methodology](#methodology)
6. [Leakage controls](#leakage-controls)
7. [Key Day 1 findings](#key-day-1-findings)
8. [Evaluation strategy](#evaluation-strategy)
9. [Repository structure](#repository-structure)
10. [Setup and reproduction](#setup-and-reproduction)
11. [Limitations and risks](#limitations-and-risks)
12. [Roadmap](#roadmap)
13. [License and attribution](#license-and-attribution)

## Problem statement

**Churn risk scoring** assigns each active customer a probability that they will have left the service by a fixed future date. Customers who leave are usually cheaper to keep than to replace, and the signals that precede a departure (falling usage, complaints, billing-band changes) are visible before the customer is gone. The earlier a likely churner is identified, the more time a retention team has to act.

The score supports one decision: **which customers should a retention team contact first, given limited capacity.** It is a ranking and prioritisation aid, not an automated action and not a causal claim about why customers leave.

## Business context and intended use

- **Prediction setup.** Features are aggregated over **months 1–9**; the label `Churn` is the customer's state at **month 12**. The three months in between are a **planning gap**: the time a retention team would realistically need to review a list, reach customers and have an effect. A score computed at the end of month 9 is therefore evaluated against what actually happened by month 12.
- **Intended use.** Rank customers by risk, select the top of the list within a review budget, and route them to retention outreach. Thresholds should come from the cost of a missed churner versus the cost of an unnecessary contact, and from how many customers the team can actually review (see [Evaluation strategy](#evaluation-strategy)).
- **Not intended for.** Automated account actions, pricing decisions, or any use on real customers without re-validation on that population. This prototype has not been validated on any company data.

## Project status

- Supervisor-approved **internal training prototype**, using public data only.
- **Day 1 complete:** project scaffold, raw data fetch, data audit, EDA and leakage assessment ([report](reports/day1_data_audit_eda.md)).
- **Day 2 complete:** deduplication, group-aware split, leakage-safe preprocessing, feature engineering and three untuned baseline models ([report](reports/day2_baseline_results.md), [experiment table](reports/day2_experiments.csv)).
- **Modeling in progress:** the baselines are not final models. Tuning, repeated cross-validation, calibration, threshold selection and the single test-set evaluation are planned for Day 3. The test set has not been scored.

## Dataset

| | |
|---|---|
| Name | **Iranian Churn**, UCI Machine Learning Repository, dataset 563 |
| Page | https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset |
| DOI | [https://doi.org/10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z) |
| License | CC BY 4.0, as listed on the UCI dataset page (the `ucimlrepo` metadata `license` field is empty) |
| Size | 3,150 records, 13 features + 1 target |
| Target | `Churn`: 495 churners (15.7%), 2,655 non-churners |
| Missing values | None |
| Provenance | Randomly collected from an Iranian telecom company's database over 12 months (per UCI) |

The dataset has no customer ID and no timestamp column. The raw download is stored untouched in `data/raw/` (see [data/README.md](data/README.md)).

## Methodology

The workflow below covers the whole prototype. Items marked ✅ are done and measured; the rest are planned and have no results yet.

| Stage | Description | Status |
|---|---|---|
| Data audit | Types, missing values, duplicates, consistency checks against UCI documentation | ✅ Day 1 |
| EDA | Distributions, outliers, cardinality, churn rate by segment | ✅ Day 1 |
| Leakage analysis | Assess `Status` and `Customer Value`; check redundant columns | ✅ Day 1 |
| Deduplication and group-aware splitting | Exact duplicates removed before splitting; identical feature vectors kept on one side of every split and CV fold | ✅ Day 2 |
| Preprocessing and feature engineering | Ordinal, binary and continuous treatment; log transform of skewed counts; five row-wise engineered features; all fitted inside the pipeline | ✅ Day 2 |
| Baseline models | Majority-class reference, logistic regression, random forest, gradient boosting (untuned) | ✅ Day 2 |
| Cross-validation | Day 2: single 5-fold stratified group CV on the training split. Planned: repeated CV, tuning inside CV, test set scored once | Partly done; repeated CV Day 3 |
| Calibration | Reliability curves, Brier score, Platt/isotonic if needed | Planned (Day 3) |
| Threshold selection | By error cost and review capacity, not a default 0.5 | Planned (Day 3) |
| Error analysis | Slice false positives/negatives by segment | Planned (Day 3–4) |
| Serving | Small FastAPI scoring service with input validation | Planned (Day 4) |

Details are in [docs/methodology.md](docs/methodology.md).

## Day 2 results: baseline models

Full detail in [reports/day2_baseline_results.md](reports/day2_baseline_results.md); every metric is in [reports/day2_experiments.csv](reports/day2_experiments.csv). Seed 42.

**Data and split.** Removing the 300 exact duplicates leaves **2,850 rows with 446 churners (15.65%)**. Rows are grouped by identical primary-feature vector (2,826 groups; 22 groups have conflicting labels, which are kept) and split ≈**60/20/20**, stratified and **group-aware**, so no feature vector appears in more than one split or CV fold. The **test set is untouched**.

| Split | Rows | Churners | Churn rate |
|---|---|---|---|
| Train | 1,710 | 268 | 15.67% |
| Validation | 570 | 89 | 15.61% |
| Test (not scored) | 570 | 89 | 15.61% |

**Validation results, primary model** (no `Status`, `Customer Value`, `Age`; scored once; chance-level PR-AUC = 0.156; precision/recall/F1 at a fixed 0.5 threshold):

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | CV PR-AUC (train, mean ± std) |
|---|---|---|---|---|---|---|
| Majority-class reference | 0.156 | 0.500 | 0.000 | 0.000 | 0.000 | 0.157 ± 0.001 |
| Logistic regression | 0.661 | 0.896 | 0.456 | 0.753 | 0.568 | 0.787 ± 0.045 |
| Random forest | 0.848 | 0.964 | 0.650 | 0.854 | 0.738 | 0.894 ± 0.040 |
| **Gradient boosting** | **0.912** | **0.979** | 0.847 | 0.809 | 0.828 | 0.935 ± 0.024 |

How to read this:
- **Gradient boosting is the leading baseline** on both validation PR-AUC and CV PR-AUC. The **ranking is indicative only**: it rests on one validation split with 89 churners and a single CV run, and validation is below the CV mean for every model. Repeated cross-validation (Day 3) is needed before choosing a model.
- **Probabilities are not yet calibrated.** The three real models use `class_weight='balanced'`, which distorts predicted probabilities. Calibration is planned for Day 3.
- **The 0.5 threshold is a placeholder.** The precision, recall, F1 and confusion matrices use it only so models can be compared; the operating threshold will come from threshold analysis by error cost and review capacity.
- **Remeasured random forest:** CV ROC-AUC 0.977 ± 0.012 and validation ROC-AUC 0.964 (primary features, deduplicated, group-aware). This replaces the exploratory ≈0.98 from Day 1, which used a different protocol. It is still very high, which indicates strong signal in the remaining features rather than leakage through the three excluded fields; it does not rule out other sources of optimism, and no time-based validation is possible.
- **`Status` sensitivity variant** (clearly labeled, never part of the primary model): validation PR-AUC changes by −0.016 (logistic regression), +0.038 (random forest) and +0.014 (gradient boosting), differences within what split noise could produce given the CV spread.

## Leakage controls

The **primary model excludes `Status`, `Customer Value` and `Age`.** Reasons, all measured on this dataset in Day 1:

- **`Status` (1 = active, 2 = non-active).** It is a strong but **not** deterministic signal: 5.3% of active customers churned versus 47.3% of non-active ones; 74.7% of churners are non-active. The concern is timing and definition: the dataset does not say when `Status` was recorded or how "non-active" is defined, and UCI documents all features as month 1–9 aggregates. Dropping it is a conservative choice pending confirmation, not a proven leak. In the exploratory random forest, removing it moved ROC-AUC from 0.984 to 0.980. **`Status` returns only in a clearly labeled sensitivity variant**, never in the primary model.
- **`Customer Value` (calculated, formula unknown).** A random forest reconstructs it from other columns with cross-validated R² = 0.99, so it adds essentially no independent information; removing it left exploratory AUC unchanged. Its provenance cannot be proven from the data, so it is excluded.
- **`Age`.** It has only 5 distinct values and maps one-to-one onto `Age Group` (15, 25, 30, 45, 55), so it is a pure recode and is redundant.

## Key Day 1 findings

All values are computed by [`src/eda.py`](src/eda.py) and reported in [reports/day1_data_audit_eda.md](reports/day1_data_audit_eda.md).

**Data quality**
- **300 exact duplicate rows** (9.5%); 465 rows belong to a duplicated group; **2,850 unique rows** remain (446 churners, 15.65%).
- **14 duplicated feature vectors carry conflicting labels.** With no customer ID we cannot tell whether duplicates are one customer repeated or different customers with identical aggregates.
- `Charge Amount` reaches **10** (7 rows) although the UCI description says 0–9.
- 154 customers (4.9%) have **0 seconds of use**; 120 rows have more distinct called numbers than calls.
- Usage columns are right-skewed with long tails (e.g. `Frequency of SMS`: 11.7% IQR outliers).

**Churn rate by segment** (overall 15.7%)

| Segment | Customers | Churn rate |
|---|---|---|
| Complains = 0 / 1 | 2,909 / 241 | 10.1% / 83.0% |
| Status active / non-active | 2,368 / 782 | 5.3% / 47.3% |
| Tariff Plan 1 (pay-as-you-go) / 2 (contractual) | 2,905 / 245 | 16.8% / 2.4% |
| Charge Amount 0 | 1,768 | 23.8% |
| Charge Amount 4–10 | 171 | 0.6% |
| Zero seconds of use | 154 | 52.6% |
| Top Seconds-of-Use quartile | 788 | 0 churners |

Small segments (e.g. Age Group 1, n = 123; Charge Amount ≥ 5) have very few churners; their rates are unstable.

## Evaluation strategy

Accuracy is uninformative here: always predicting "no churn" scores 84.3% (84.4% after deduplication). Day 2 reports the metrics below except calibration and threshold analysis, which are planned for Day 3:

- **ROC-AUC** for overall ranking quality.
- **PR-AUC** as the headline metric. With 15.7% positives, ROC-AUC can look strong while precision at useful recall is poor; PR-AUC directly reflects the precision/recall trade-off on the minority class.
- **Precision, recall, F1 and confusion matrices** at the chosen operating threshold.
- **Calibration** (reliability curve, Brier score), because a retention team may read the score as a probability.
- **Threshold analysis by error cost and review capacity.** A false negative (missed churner) and a false positive (unnecessary outreach) have different costs, and a team can review only a limited number of customers. The threshold is chosen from explicit cost assumptions and a review budget (e.g. precision and recall at top-k), not defaulted to 0.5. No cost figures are assumed in this repository; they must come from the business owner.

## Repository structure

```
.
├── README.md
├── requirements.txt            runtime dependencies
├── requirements-dev.txt        test dependencies
├── data/
│   ├── README.md               data provenance
│   ├── raw/                    untouched UCI download + metadata
│   └── processed/              split_assignments.csv (row id, group id, split)
├── docs/
│   └── methodology.md          technical write-up
├── notebooks/                  exploratory notebooks (empty on Day 1)
├── reports/
│   ├── day1_data_audit_eda.md  Day 1 audit and EDA
│   ├── day2_baseline_results.md  Day 2 baseline results
│   ├── day2_experiments.csv    machine-readable experiment table
│   └── figures/
├── src/
│   ├── data.py                 loader (normalises column names in memory)
│   ├── fetch_data.py           downloads dataset 563 via ucimlrepo
│   ├── eda.py                  generates the Day 1 report
│   ├── splits.py               dedup, feature-vector groups, group-aware split
│   ├── features.py             engineered features and preprocessing pipeline
│   └── train_baselines.py      CV, validation scoring, Day 2 report and CSV
└── tests/
    ├── test_data.py            data sanity tests
    └── test_day2.py            split, leakage-exclusion and pipeline tests
```

## Setup and reproduction

Requires Python 3.12 (developed on 3.12.5).

```bash
git clone https://github.com/neehanthreddym/customer-churn-risk-prototype.git
cd customer-churn-risk-prototype
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt

python src/fetch_data.py    # optional: re-download dataset 563 into data/raw/
python src/eda.py           # regenerates reports/day1_data_audit_eda.md and figures
python src/train_baselines.py   # Day 2: split, CV, validation scoring; writes the Day 2 report and CSV
pytest -q                   # data and pipeline tests
```

`src/eda.py` uses a fixed random seed (42) and computes every number in the report. Package versions are not pinned in `requirements.txt` yet; the Day 1 run used pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0, matplotlib 3.11.2, seaborn 0.13.2 and ucimlrepo 0.0.7.

## Limitations and risks

- **Public historical data from one telecom.** Effect sizes and thresholds do not transfer to any other population.
- **No timestamps and no customer IDs.** A time-based split is impossible, so validation is not a forward-in-time estimate, and duplicates cannot be resolved to customers.
- **Duplicate and conflicting-label rows.** 300 exact duplicates and 14 conflicting-label feature vectors need an explicit, documented rule.
- **Unusually strong signal.** The Day 1 random-forest ROC-AUC of about 0.98 was an **exploratory and potentially optimistic** leakage probe, not a model result. Remeasured in Day 2 after deduplication, leakage-field removal and group-aware splitting, it is 0.977 ± 0.012 (CV) and 0.964 (validation): still very high. Part of the separation is visible in simple segments (e.g. 0 churners among 788 top-quartile-usage customers; Complains = 1 churns at 83.0%). Treat all scores as optimistic until validated on data with timestamps.
- **Baselines only.** Day 2 models are untuned, uncalibrated and evaluated at a placeholder 0.5 threshold on one validation split with 89 churners. The model ranking is indicative, not conclusive.
- **Documentation gaps.** `Status` timing/definition, the `Customer Value` formula and the units of usage fields are not documented.
- **No causal interpretation.** The score ranks risk; it does not explain why customers leave or what intervention would work. Complaints, for instance, may follow rather than precede a decision to leave.

## Roadmap

| Day | Focus |
|---|---|
| 1 ✅ | Scaffold, data fetch, audit, EDA, leakage assessment |
| 2 ✅ | Deduplicated (2,850 rows, 15.65% churn), group-aware 60/20/20 split, leakage-safe preprocessing and feature engineering, logistic regression / random forest / gradient boosting baselines, `Status` sensitivity variant, remeasured exploratory AUC |
| 3 | Hyperparameter tuning inside repeated group-aware CV, probability calibration, threshold selection by cost and review capacity, single final evaluation on the test set |
| 4 | Error analysis by segment, model card, FastAPI scoring service, input validation, monitoring plan |

## License and attribution

- **Dataset:** *Iranian Churn*, UCI Machine Learning Repository (dataset 563), DOI [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z), licensed **CC BY 4.0** per the UCI dataset page. Attribution is required; cite the DOI and the UCI page. The `ucimlrepo` metadata lists no creators, so none are named here.
- **Code and documentation in this repository:** no license has been selected yet; until one is added, all rights are reserved by the author.
