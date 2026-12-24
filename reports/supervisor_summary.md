# Churn-risk prototype — one-page summary

Data: UCI Iranian Churn (dataset 563, DOI 10.24432/C5JW3Z, CC BY 4.0). Training prototype; not in production use.

**Question.** From months 1–9 of usage, which customers have churned by month 12, and whom would a team review first?

**Data.** 3,150 rows; 2,850 after removing exact duplicates, 15.65% churn. Split 60/20/20, grouped so identical feature vectors stay together. `Status`, `Customer Value` and `Age` are excluded.

**Model.** HistGradientBoosting with sigmoid calibration. Repeated cross-validation PR-AUC 0.945 ± 0.021 (tuning changed it by +0.004).

**Final test (570 rows, 89 churners; model and threshold locked before test scoring).**

| Measure | Value |
|---|---|
| PR-AUC (chance 0.156) | 0.900 (95% interval 0.841–0.945) |
| ROC-AUC | 0.970 |
| Brier score | 0.0392 |
| Default rule (score ≥ 0.1235) | 116 flagged; precision 0.698; recall 0.910 |

**Review queues (test).**

| queue | customers | churners found | precision | recall |
|---|---|---|---|---|
| top 5% | 29 | 28 | 0.966 | 0.315 |
| top 10% | 57 | 52 | 0.912 | 0.584 |
| top 20% | 114 | 81 | 0.711 | 0.910 |

**Cautions.**
- The default rule is a placeholder. Queue size must come from real contact capacity.
- High churn risk is not the same as being persuadable; no save rate or business value was estimated.
- No timestamps, so performance over time is unknown. Day 1 exploration used the whole dataset, including rows that later became test rows, and informed the feature exclusions, so the test figures are likely somewhat optimistic.
- The output is a churn score for ranking and queue decisions, not a probability of churn; mid-range scores still understate observed churn.

**Next.** Agree capacity and error costs; validate on time-stamped company data; test outreach with a holdout.
