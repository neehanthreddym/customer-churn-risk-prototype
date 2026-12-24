# Customer Churn-Risk Scoring Prototype

A leakage-aware, reproducible prototype for scoring telecom customers by churn risk, built on the UCI Iranian Churn dataset for internal training.

## Contents

1. [Problem statement](#problem-statement)
2. [Business context and intended use](#business-context-and-intended-use)
3. [Project status](#project-status)
4. [Dataset](#dataset)
5. [Methodology](#methodology)
6. [Day 2 results: baseline models](#day-2-results-baseline-models)
7. [Day 3 results: selected model](#day-3-results-selected-model)
8. [Using the model](#using-the-model)
9. [Leakage controls](#leakage-controls)
10. [Key Day 1 findings](#key-day-1-findings)
11. [Evaluation strategy](#evaluation-strategy)
12. [Repository structure](#repository-structure)
13. [Setup and reproduction](#setup-and-reproduction)
14. [Limitations and risks](#limitations-and-risks)
15. [Roadmap](#roadmap)
16. [License and attribution](#license-and-attribution)

## Problem statement

**Churn risk scoring** gives each active customer a score that ranks how likely they are to have left the service by a fixed future date. Customers who leave are usually cheaper to keep than to replace, and the signals that precede a departure (falling usage, complaints, billing-band changes) are visible before the customer is gone. The earlier a likely churner is identified, the more time a retention team has to act.

The score supports one decision: **which customers should a retention team contact first, given limited capacity.** It is a ranking and prioritisation aid, not an automated action and not a causal claim about why customers leave.

## Business context and intended use

- **Prediction setup.** Features are aggregated over **months 1–9**; the label `Churn` is the customer's state at **month 12**. The three months in between are a **planning gap**: the time a retention team would realistically need to review a list, reach customers and have an effect. A score computed at the end of month 9 is therefore evaluated against what actually happened by month 12.
- **Intended use.** Rank customers by risk, select the top of the list within a review budget, and route them to retention outreach. Thresholds should come from the cost of a missed churner versus the cost of an unnecessary contact, and from how many customers the team can actually review (see [Evaluation strategy](#evaluation-strategy)).
- **Not intended for.** Automated account actions, pricing decisions, or any use on real customers without re-validation on that population. This prototype has not been validated on any company data.

## Project status

- Supervisor-approved **internal training prototype** built on the UCI Iranian Churn dataset.
- **Day 1 complete:** project scaffold, raw data fetch, data audit, EDA and leakage assessment ([report](reports/day1_data_audit_eda.md)).
- **Day 2 complete:** deduplication, group-aware split, leakage-safe preprocessing, feature engineering and three untuned baseline models ([report](reports/day2_baseline_results.md), [experiment table](reports/day2_experiments.csv)).
- **Day 3 complete:** repeated group-aware cross-validation, bounded tuning, calibration, capacity and threshold analysis, error analysis, one final test evaluation, a saved model and a local FastAPI service ([model report](reports/day3_model_report.md), [one-page summary](reports/supervisor_summary.md)).
- **Still a prototype:** not deployed and not used on any real customers. No model card or monitoring yet.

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
| Cross-validation and tuning | 5-fold × 5 seeds stratified group CV; 30-configuration search | ✅ Day 3 |
| Calibration | Sigmoid and isotonic compared on reliability, Brier score and log loss | ✅ Day 3 |
| Operating rule | Review-capacity queues and thresholds (no cost figures assumed) | ✅ Day 3 |
| Error analysis | False positives and negatives by segment | ✅ Day 3 |
| Final test evaluation | Model and threshold locked before test scoring and not changed after | ✅ Day 3 |
| Serving | Local FastAPI prototype with input validation | ✅ Day 3 |
| Model card and monitoring | Intended-use record, drift and data-quality checks | Planned |

Details are in [docs/methodology.md](docs/methodology.md).

## Day 2 results: baseline models

*Snapshot as of Day 2; the Day 3 section below supersedes its open items.*

Full detail in [reports/day2_baseline_results.md](reports/day2_baseline_results.md); every metric is in [reports/day2_experiments.csv](reports/day2_experiments.csv). Seed 42.

**Data and split.** Removing the 300 exact duplicates leaves **2,850 rows with 446 churners (15.65%)**. Rows are grouped by identical primary-feature vector (2,826 groups; 22 groups have conflicting labels, which are kept) and split ≈**60/20/20**, stratified and **group-aware**, so no feature vector appears in more than one split or CV fold. The test set was not scored in Day 2.

| Split | Rows | Churners | Churn rate |
|---|---|---|---|
| Train | 1,710 | 268 | 15.67% |
| Validation | 570 | 89 | 15.61% |
| Test (not scored) | 570 | 89 | 15.61% |

**Validation results, primary model** (no `Status`, `Customer Value`, `Age`; one read per model; chance-level PR-AUC = 0.156; precision/recall/F1 at a fixed 0.5 threshold):

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | CV PR-AUC (train, mean ± std) |
|---|---|---|---|---|---|---|
| Majority-class reference | 0.156 | 0.500 | 0.000 | 0.000 | 0.000 | 0.157 ± 0.001 |
| Logistic regression | 0.661 | 0.896 | 0.456 | 0.753 | 0.568 | 0.787 ± 0.045 |
| Random forest | 0.848 | 0.964 | 0.650 | 0.854 | 0.738 | 0.894 ± 0.040 |
| **Gradient boosting** | **0.912** | **0.979** | 0.847 | 0.809 | 0.828 | 0.935 ± 0.024 |

How to read this:
- **Gradient boosting is the leading baseline** on both validation PR-AUC and CV PR-AUC. The **ranking is indicative only**: it rests on one validation split with 89 churners and a single CV run, and validation is below the CV mean for every model. The model was chosen after repeated cross-validation in Day 3.
- **Day 2 scores were not calibrated.** The three real models used `class_weight='balanced'`, which distorts the model scores. Calibration followed in Day 3.
- **The 0.5 threshold was a placeholder.** The Day 2 precision, recall, F1 and confusion matrices used it only so models could be compared; Day 3 replaced it with a capacity-based threshold.
- **Remeasured random forest:** CV ROC-AUC 0.977 ± 0.012 and validation ROC-AUC 0.964 (primary features, deduplicated, group-aware). This replaces the exploratory ≈0.98 from Day 1, which used a different protocol. It is still very high, which indicates strong signal in the remaining features rather than leakage through the three excluded fields; it does not rule out other sources of optimism, and no time-based validation is possible.
- **`Status` sensitivity variant** (clearly labeled, never part of the primary model): validation PR-AUC changes by −0.016 (logistic regression), +0.038 (random forest) and +0.014 (gradient boosting), differences within what split noise could produce given the CV spread.

## Day 3 results: selected model

Full detail in [reports/day3_model_report.md](reports/day3_model_report.md).

- **Repeated CV** (training set, 25 folds, Day 2 settings), PR-AUC mean ± std: logistic regression 0.786 ± 0.039, random forest 0.895 ± 0.027, gradient boosting 0.941 ± 0.019.
- **Tuning:** 30 configurations. Selected `HistGradientBoostingClassifier` (learning_rate 0.1, max_iter 400, max_leaf_nodes 31, balanced class weight): CV PR-AUC 0.945 ± 0.021. The +0.004 gain is smaller than the fold spread.
- **Calibration:** sigmoid calibration lowered validation Brier score from 0.0420 to 0.0385 and log loss from 0.172 to 0.134. Mid-range calibrated scores still understate observed churn, so the output is a **churn score** for ranking and queue decisions, not a probability of churn.
- **Operating rule (prototype default):** flag if score ≥ 0.1235, the validation top-20% cutoff. A real team must set the queue size from its contact capacity.

**Final test evaluation** (570 rows, 89 churners; model, calibration and threshold locked before test scoring and not changed after; reproduction reruns rescored the test set with identical results): PR-AUC **0.900** (95% interval 0.841–0.945; chance 0.156), ROC-AUC **0.970**, Brier 0.0392, log loss 0.143. At the operating rule: 116 flagged, precision 0.698, recall 0.910, F1 0.790 (81 true positives, 35 false positives, 8 false negatives, 446 true negatives).

| Test review queue | Customers | Churners found | Precision | Recall |
|---|---|---|---|---|
| Top 5% | 29 | 28 | 0.966 | 0.315 |
| Top 10% | 57 | 52 | 0.912 | 0.584 |
| Top 20% | 114 | 81 | 0.711 | 0.910 |

The test estimate is likely somewhat optimistic: Day 1 exploration used the whole dataset, including rows that later became test rows, and informed the feature exclusions. **High churn risk does not mean a customer can be saved:** the model makes no causal or uplift claim about the effect of contacting anyone.

## Using the model

The model binary (`models/churn_model.joblib`) is **not** stored in the repository; rebuild it after cloning. Its metadata, including the recorded evaluation results, is tracked in [models/model_metadata.json](models/model_metadata.json).

### Fresh clone: rebuild, test and serve

Run from the repository root:

```bash
# a. install the pinned requirements
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt

# b. rebuild models/churn_model.joblib (about 4 minutes on 11 CPU cores)
python src/train_day3.py --no-test

# c. run the test suite
pytest -q

# d. start the service
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

`--no-test` reruns repeated cross-validation, tuning, calibration and threshold selection on the training and validation splits and saves the model file. It **does not score the test set** and does not rewrite any report, metrics file, figure or `models/model_metadata.json`. It stops with an error if the rebuilt threshold or validation metrics differ from the recorded ones, so the rebuilt file matches the evaluated model. The test metrics shown in the rebuilt file's metadata are copied from `models/model_metadata.json`. Before step b, the model and API tests are skipped because the file is missing.

Running `python src/train_day3.py` without the flag also scores the test set and rewrites the Day 3 reports; it is only needed to reproduce the final evaluation.

### Calling the service

```bash
curl http://127.0.0.1:8000/health
curl -H "content-type: application/json" -d '{"call_failure": 8, "complains": 0, "subscription_length": 38, "charge_amount": 0, "seconds_of_use": 4370, "frequency_of_use": 71, "frequency_of_sms": 5, "distinct_called_numbers": 17, "age_group": 3, "tariff_plan": 1}' http://127.0.0.1:8000/predict
```

Real response from a local test call (the input is the first row of the public dataset):

```json
{"churn_score":0.0051582511015802164,"score_type":"sigmoid-calibrated score","predicted_label":0,"operating_threshold":0.12351523148820905,"operating_rule":"prototype default: flag if score >= threshold (validation top-20% cutoff); a real team must set N from contact capacity","model_version":"1.0.0"}
```

`churn_score` is a calibrated churn score for ranking and queue decisions, not a probability of churn. All ten fields are required integers. Unknown fields, including `Status`, `Customer Value` and `Age`, are rejected with HTTP 422.

Scoring from Python:

```python
from src.data import load_raw
from src.scoring import load_artifact, score_frame

art = load_artifact()                       # models/churn_model.joblib
print(art["metadata"]["model_version"])
print(score_frame(art, load_raw().head()))  # raw column names; only the 10 primary features are read
```

The artifact is a joblib pickle: load only files you trust, use scikit-learn 1.10.0 (pinned in `requirements.txt`) and keep `src` importable. The service has no authentication and is meant for local use only.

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

Accuracy is uninformative here: always predicting "no churn" scores 84.3% (84.4% after deduplication). The metrics used are:

- **ROC-AUC** for overall ranking quality.
- **PR-AUC** as the headline metric. With 15.7% positives, ROC-AUC can look strong while precision at useful recall is poor; PR-AUC directly reflects the precision/recall trade-off on the minority class.
- **Precision, recall, F1 and confusion matrices** at the chosen operating threshold.
- **Calibration** (reliability curve, Brier score), because a retention team may read the score as a probability.
- **Threshold analysis by error cost and review capacity.** A false negative (missed churner) and a false positive (unnecessary outreach) have different costs, and a team can review only a limited number of customers. The Day 3 threshold was chosen from review capacity only (precision and recall at top-k), not defaulted to 0.5. No cost figures are assumed in this repository; cost-based selection would need them from the business owner.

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
├── models/                     saved model and metadata
├── notebooks/                  exploratory notebooks (empty on Day 1)
├── reports/
│   ├── day1_data_audit_eda.md  Day 1 audit and EDA
│   ├── day2_baseline_results.md  Day 2 baseline results
│   ├── day2_experiments.csv    machine-readable experiment table
│   ├── day3_model_report.md    selection, calibration, capacity, errors, final test
│   ├── day3_*.csv / .json      repeated CV, tuning, metrics
│   ├── supervisor_summary.md   one-page summary
│   └── figures/
├── src/
│   ├── data.py                 loader (normalises column names in memory)
│   ├── fetch_data.py           downloads dataset 563 via ucimlrepo
│   ├── eda.py                  generates the Day 1 report
│   ├── splits.py               dedup, feature-vector groups, group-aware split
│   ├── features.py             engineered features and preprocessing pipeline
│   ├── train_baselines.py      CV, validation scoring, Day 2 report and CSV
│   ├── train_day3.py           selection, lock, final test, artifact
│   ├── evaluation.py           metric, queue and segment helpers
│   ├── report_day3.py          Day 3 report writers
│   ├── scoring.py              load the artifact and score
│   └── api.py                  FastAPI service
└── tests/
    ├── test_data.py            data sanity tests
    ├── test_day2.py            split, leakage-exclusion and pipeline tests
    ├── test_day3.py            queue/threshold helpers and artifact tests
    └── test_api.py             service tests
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
python src/train_day3.py --no-test   # Day 3: rebuild the model file only (no test scoring)
python src/train_day3.py        # optional: full Day 3 run, rescores the test set and rewrites Day 3 reports
pytest -q                   # data, pipeline, model and API tests
```

`src/eda.py` uses a fixed random seed (42) and computes every number in the report. Package versions are pinned in `requirements.txt` (including pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0, matplotlib 3.11.2, seaborn 0.13.2 and ucimlrepo 0.0.7).

## Limitations and risks

- **Public historical data from one telecom.** Effect sizes and thresholds do not transfer to any other population.
- **No timestamps and no customer IDs.** A time-based split is impossible, so validation is not a forward-in-time estimate, and duplicates cannot be resolved to customers.
- **Duplicate and conflicting-label rows.** 300 exact duplicates and 14 conflicting-label feature vectors need an explicit, documented rule.
- **Unusually strong signal.** The Day 1 random-forest ROC-AUC of about 0.98 was an **exploratory and potentially optimistic** leakage probe, not a model result. Remeasured in Day 2 after deduplication, leakage-field removal and group-aware splitting, it is 0.977 ± 0.012 (CV) and 0.964 (validation): still very high. Part of the separation is visible in simple segments (e.g. 0 churners among 788 top-quartile-usage customers; Complains = 1 churns at 83.0%). Treat all scores as optimistic until validated on data with timestamps.
- **Small evaluation sets.** Validation and test each have 89 churners, and validation was reused for the baseline comparison, the calibration choice and the operating rule.
- **Test set caveat.** Day 1 exploration saw the whole dataset, so the final test figures are likely somewhat optimistic.
- **Documentation gaps.** `Status` timing/definition, the `Customer Value` formula and the units of usage fields are not documented.
- **No causal interpretation.** The score ranks risk; it does not explain why customers leave or what intervention would work. Complaints, for instance, may follow rather than precede a decision to leave.

## Roadmap

| Day | Focus |
|---|---|
| 1 ✅ | Scaffold, data fetch, audit, EDA, leakage assessment |
| 2 ✅ | Deduplicated (2,850 rows, 15.65% churn), group-aware 60/20/20 split, leakage-safe preprocessing and feature engineering, logistic regression / random forest / gradient boosting baselines, `Status` sensitivity variant, remeasured exploratory AUC |
| 3 ✅ | Repeated group-aware CV, bounded tuning, calibration, capacity and threshold analysis, error analysis, final test evaluation, model artifact, local FastAPI service |
| 4 | Model card, monitoring plan, contact-capacity and error-cost inputs from a business owner |

## License and attribution

- **Dataset:** *Iranian Churn*, UCI Machine Learning Repository (dataset 563), DOI [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z), licensed **CC BY 4.0** per the UCI dataset page. Attribution is required; cite the DOI and the UCI page. The `ucimlrepo` metadata lists no creators, so none are named here.
- **Code and documentation in this repository:** no license has been selected yet; until one is added, all rights are reserved by the author.
