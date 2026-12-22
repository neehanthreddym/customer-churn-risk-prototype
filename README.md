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
- **Modeling in progress:** no model has been trained as a deliverable yet. The only model scores in this repository are exploratory leakage probes (see [Limitations](#limitations-and-risks)).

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

The workflow below is the plan for the whole prototype. Items marked ✅ are done; the rest are planned and have no results yet.

| Stage | Description | Status |
|---|---|---|
| Data audit | Types, missing values, duplicates, consistency checks against UCI documentation | ✅ Day 1 |
| EDA | Distributions, outliers, cardinality, churn rate by segment | ✅ Day 1 |
| Leakage analysis | Assess `Status` and `Customer Value`; check redundant columns | ✅ Day 1 |
| Deduplication and group-aware splitting | Remove exact duplicates before splitting; keep identical feature vectors on one side of every split | Planned (Day 2) |
| Preprocessing | Ordinal, binary and continuous treatment; skew handling; fitted inside the CV pipeline only | Planned (Day 2) |
| Baseline models | Majority-class and logistic regression, then tree-based models | Planned (Day 2–3) |
| Cross-validation | Stratified, group-aware, repeated; test set touched once | Planned (Day 3) |
| Calibration | Reliability curves, Brier score, Platt/isotonic if needed | Planned (Day 3) |
| Threshold selection | By error cost and review capacity, not a default 0.5 | Planned (Day 3) |
| Error analysis | Slice false positives/negatives by segment | Planned (Day 3–4) |
| Serving | Small FastAPI scoring service with input validation | Planned (Day 4) |

Details are in [docs/methodology.md](docs/methodology.md).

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

Accuracy is uninformative here: always predicting "no churn" scores 84.3%. Planned metrics:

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
│   └── raw/                    untouched UCI download + metadata
├── docs/
│   └── methodology.md          technical write-up
├── notebooks/                  exploratory notebooks (empty on Day 1)
├── reports/
│   ├── day1_data_audit_eda.md  Day 1 audit and EDA
│   └── figures/
├── src/
│   ├── data.py                 loader (normalises column names in memory)
│   ├── fetch_data.py           downloads dataset 563 via ucimlrepo
│   └── eda.py                  generates the Day 1 report
└── tests/
    └── test_data.py            data sanity tests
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
pytest -q                   # data sanity tests
```

`src/eda.py` uses a fixed random seed (42) and computes every number in the report. Package versions are not pinned in `requirements.txt` yet; the Day 1 run used pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0, matplotlib 3.11.2, seaborn 0.13.2 and ucimlrepo 0.0.7.

## Limitations and risks

- **Public historical data from one telecom.** Effect sizes and thresholds do not transfer to any other population.
- **No timestamps and no customer IDs.** A time-based split is impossible, so validation is not a forward-in-time estimate, and duplicates cannot be resolved to customers.
- **Duplicate and conflicting-label rows.** 300 exact duplicates and 14 conflicting-label feature vectors need an explicit, documented rule.
- **Unusually strong exploratory signal.** A random forest reached ROC-AUC of about 0.98 in a quick Day 1 leakage probe (5-fold stratified CV, no tuning). This figure is **exploratory and potentially optimistic**; it is **not** a final model result. It will be remeasured after deduplication and removal of the leakage fields. Part of it is visible in simple segments (e.g. 0 churners among 788 top-quartile-usage customers; Complains = 1 churns at 83.0%).
- **Documentation gaps.** `Status` timing/definition, the `Customer Value` formula and the units of usage fields are not documented.
- **No causal interpretation.** The score ranks risk; it does not explain why customers leave or what intervention would work. Complaints, for instance, may follow rather than precede a decision to leave.

## Roadmap

| Day | Focus |
|---|---|
| 1 ✅ | Scaffold, data fetch, audit, EDA, leakage assessment |
| 2 | Deduplicate (report row count and churn rate), group-aware train/validation/test split, preprocessing pipeline, baselines (majority class, logistic regression); `Status` sensitivity variant |
| 3 | Tree-based models, repeated CV, remeasure the exploratory ~0.98 AUC, calibration, threshold selection by cost and review capacity |
| 4 | Error analysis by segment, model card, FastAPI scoring service, input validation, monitoring plan |

## License and attribution

- **Dataset:** *Iranian Churn*, UCI Machine Learning Repository (dataset 563), DOI [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z), licensed **CC BY 4.0** per the UCI dataset page. Attribution is required; cite the DOI and the UCI page. The `ucimlrepo` metadata lists no creators, so none are named here.
- **Code and documentation in this repository:** no license has been selected yet; until one is added, all rights are reserved by the author.
