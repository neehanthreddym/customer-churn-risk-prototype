"""Day 2: dedup -> group-aware split -> leakage-safe pipelines -> baseline models.

Evaluates on (a) 5-fold stratified GROUP CV inside the training split and (b) the validation
split, once. The TEST split is assigned and saved but is never scored here (Day 3).
Writes: data/processed/split_assignments.csv, reports/day2_experiments.csv,
        reports/day2_baseline_results.md
Run:  python src/train_baselines.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import ROOT, TARGET, load_raw  # noqa: E402
from src.features import ENGINEERED_BINARY, ENGINEERED_NUMERIC, build_pipeline  # noqa: E402
from src.splits import (ALL_FEATURES, EXCLUDED, PRIMARY_RAW, SEED, SENSITIVITY_RAW, add_group_ids,  # noqa: E402
                        deduplicate, describe_split, group_summary, make_split)

THRESHOLD = 0.5          # fixed default for P/R/F1/confusion; Day 3 selects thresholds by cost/capacity
CV_FOLDS = 5
PROCESSED = ROOT / "data" / "processed"
EXPERIMENTS_CSV = ROOT / "reports" / "day2_experiments.csv"
REPORT = ROOT / "reports" / "day2_baseline_results.md"
DAY1_REPORT = ROOT / "reports" / "day1_data_audit_eda.md"
METRICS = ["roc_auc", "pr_auc", "precision", "recall", "f1"]

MODELS = {
    "Majority-class (prior) reference": (DummyClassifier(strategy="prior"), False),
    "Logistic regression": (LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED), True),
    "Random forest": (RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                                             random_state=SEED, n_jobs=-1), False),
    "Gradient boosting (HistGradientBoosting)": (HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0,
        class_weight="balanced", early_stopping=False, random_state=SEED), False),
}
VARIANTS = {"primary": PRIMARY_RAW, "sensitivity (+Status)": SENSITIVITY_RAW}


def score(y, p):
    pred = (p >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def day1_exploratory_rf_auc() -> float:
    for line in DAY1_REPORT.read_text().splitlines():
        if line.startswith("| all 13 features |"):
            return float(line.split("|")[4])      # 'RandForest AUC (full data)'
    raise RuntimeError("Could not find the Day 1 exploratory RF AUC row; Day 1 report format changed.")


def md_table(df: pd.DataFrame, fmt="{:.3f}") -> str:
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for i, r in df.iterrows():
        out.append("| " + " | ".join([str(i)] + [fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r]) + " |")
    return "\n".join(out)


def main():
    raw = load_raw()
    dedup = deduplicate(raw)
    n_raw, n_dedup = len(raw), len(dedup)
    assert raw.isna().sum().sum() == 0
    groups = add_group_ids(dedup, PRIMARY_RAW)
    split = make_split(dedup, groups, SEED)
    sdesc = describe_split(dedup, split, groups)
    gs_primary = group_summary(dedup, PRIMARY_RAW)
    gs_all13 = group_summary(dedup, ALL_FEATURES)
    # ---- hard checks that the split honours the rules ----
    for a in ["train", "val", "test"]:
        for b in ["train", "val", "test"]:
            if a < b:
                assert not (set(groups[split == a]) & set(groups[split == b])), f"group leak {a}/{b}"
    assert split.notna().all() and len(split) == n_dedup

    PROCESSED.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"raw_row_id": dedup.index, "group_id": groups.values, "split": split.values}).to_csv(
        PROCESSED / "split_assignments.csv", index=False)

    tr, va = dedup[split == "train"], dedup[split == "val"]
    ytr, yva = tr[TARGET].to_numpy(), va[TARGET].to_numpy()
    gtr = groups[split == "train"].to_numpy()
    cv = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    folds = list(cv.split(tr, ytr, gtr))
    for a, b in folds:
        assert not (set(gtr[a]) & set(gtr[b])), "group leak across CV folds"
    fold_sizes = [(len(a), len(b), int(ytr[b].sum())) for a, b in folds]

    base_info = {"seed": SEED, "n_raw_rows": n_raw, "n_dedup_rows": n_dedup,
                 "dedup_churners": int(dedup[TARGET].sum()), "dedup_churn_rate": float(dedup[TARGET].mean()),
                 "n_train": len(tr), "n_val": len(va), "n_test": int((split == "test").sum()),
                 "train_churn_rate": float(ytr.mean()), "val_churn_rate": float(yva.mean()),
                 "test_churn_rate": float(dedup.loc[split == "test", TARGET].mean()),
                 "threshold": THRESHOLD, "cv_folds": CV_FOLDS}
    records = []
    for vname, raw_cols in VARIANTS.items():
        variant = "sensitivity" if vname.startswith("sens") else "primary"
        Xtr, Xva = tr[raw_cols], va[raw_cols]
        for mname, (est, scale) in MODELS.items():
            pipe = build_pipeline(est, variant, scale)
            params = {k: v for k, v in est.get_params(deep=False).items() if v != "deprecated"}
            common = {**base_info, "variant": vname, "model": mname, "features_raw": "|".join(raw_cols),
                      "excluded_fields": "|".join(EXCLUDED if variant == "primary" else [c for c in EXCLUDED if c != "Status"]),
                      "engineered": "|".join(ENGINEERED_NUMERIC + ENGINEERED_BINARY),
                      "params": json.dumps(params, default=str, sort_keys=True)}
            # ---- CV on training split only ----
            per_fold, oof_cm = [], np.zeros(4, dtype=int)
            for a, b in folds:
                m = clone(pipe).fit(Xtr.iloc[a], ytr[a])
                s = score(ytr[b], m.predict_proba(Xtr.iloc[b])[:, 1]); per_fold.append(s)
                oof_cm += np.array([s["tn"], s["fp"], s["fn"], s["tp"]])
            cvdf = pd.DataFrame(per_fold)
            rec = {**common, "eval_scope": "cv_train_mean", "n_eval": len(tr),
                   "eval_positive_rate": float(ytr.mean()), "pr_auc_chance_level": float(ytr.mean())}
            for k in METRICS:
                rec[k] = float(cvdf[k].mean()); rec[k + "_std"] = float(cvdf[k].std(ddof=1))
            rec.update(dict(zip(["tn", "fp", "fn", "tp"], map(int, oof_cm))))   # summed over folds
            records.append(rec)
            # ---- fit on full train, score validation once ----
            m = clone(pipe).fit(Xtr, ytr)
            s = score(yva, m.predict_proba(Xva)[:, 1])
            rec = {**common, "eval_scope": "validation", "n_eval": len(va),
                   "eval_positive_rate": float(yva.mean()), "pr_auc_chance_level": float(yva.mean()), **s}
            records.append(rec)
            print(f"{vname:22s} {mname:42s} CV PR-AUC {cvdf['pr_auc'].mean():.3f} | val ROC {s['roc_auc']:.3f} PR {s['pr_auc']:.3f}")
    exp = pd.DataFrame(records)
    exp.insert(0, "experiment_id", [f"d2-{i+1:02d}" for i in range(len(exp))])
    exp.to_csv(EXPERIMENTS_CSV, index=False)
    write_report(exp, sdesc, gs_primary, gs_all13, fold_sizes, base_info, raw, dedup, m_example=pipe)


def write_report(exp, sdesc, gs_primary, gs_all13, fold_sizes, bi, raw, dedup, m_example):
    P = lambda x: f"{100 * x:.1f}%"
    day1_auc = day1_exploratory_rf_auc()
    val = exp[exp.eval_scope == "validation"].set_index(["variant", "model"])
    cvm = exp[exp.eval_scope == "cv_train_mean"].set_index(["variant", "model"])
    w = []; a = w.append
    a("# Day 2 — Preprocessing, Feature Engineering and Baseline Models\n")
    a("> **Public data, not company data** (UCI *Iranian Churn*, dataset 563, DOI [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z), CC BY 4.0 per the UCI page). "
      "Supervisor-approved internal training prototype. All numbers are produced by `src/train_baselines.py`; the machine-readable table is `reports/day2_experiments.csv`.\n")
    a("## 1. Reproduce\n")
    a("```bash\nsource .venv/bin/activate\npython src/train_baselines.py   # split + CV + validation; writes this report and the CSV\npytest -q\n```\n")
    a(f"Seed {SEED}. pandas {pd.__version__}, numpy {np.__version__}, scikit-learn {sklearn.__version__}. Decision threshold for precision/recall/F1/confusion matrices is a fixed {THRESHOLD}; it is **not** tuned (Day 3 selects thresholds by error cost and review capacity).\n")
    a("## 2. Data and split\n")
    a(f"- Raw rows: **{bi['n_raw_rows']:,}**. After removing exact duplicate rows (all 14 columns incl. target): **{bi['n_dedup_rows']:,}** rows, **{bi['dedup_churners']}** churners, churn rate **{P(bi['dedup_churn_rate'])}** ({bi['dedup_churn_rate']*100:.2f}%). Removed: {bi['n_raw_rows']-bi['n_dedup_rows']}. Day 1 reference (2,850 rows, 15.6%) is reproduced." if (bi['n_dedup_rows'] == 2850) else f"- Raw rows: {bi['n_raw_rows']:,}; deduplicated: {bi['n_dedup_rows']:,} rows, churn rate {P(bi['dedup_churn_rate'])}. **Differs from the Day 1 reference (2,850 rows) — investigate.**")
    a(f"- **Group key = identical primary-feature vector** (the {len(PRIMARY_RAW)} primary raw features). Groups: {gs_primary['n_groups']:,}; groups with more than one row: {gs_primary['groups_with_multiple_rows']} ({gs_primary['rows_in_multi_row_groups']} rows); groups with **conflicting labels**: {gs_primary['groups_with_conflicting_labels']}. "
      f"Over all 13 raw features: {gs_all13['n_groups']:,} groups, {gs_all13['groups_with_conflicting_labels']} conflicting-label vectors (Day 1 reported 14). Conflicting rows are **kept**; each group lands in exactly one split/fold. The primary key is coarser than the 13-feature key (it ignores `Status`, `Customer Value`, `Age`), so it merges rows that differ only in those fields and therefore finds more conflicting groups ({gs_primary['groups_with_conflicting_labels']} vs {gs_all13['groups_with_conflicting_labels']}); this is the key the splits use.")
    a("- Split: two-stage `StratifiedGroupKFold` (seed 42), ≈60/20/20, stratified on `Churn`, grouped by feature vector. No time-based split (no timestamps). Assertions in the script verify zero group overlap between train/val/test and between CV folds.\n")
    sd = sdesc.copy(); sd["churn_rate"] = sd["churn_rate"].map(lambda v: f"{100*v:.2f}%")
    a(md_table(sd) + "\n")
    a("Assignments are saved in `data/processed/split_assignments.csv`. **The test split is never scored on Day 2.** Group-level stratification is approximate, hence the small differences in churn rate between splits.\n")
    a(f"Training CV folds ({CV_FOLDS}-fold stratified group CV): " + "; ".join(f"fold {i+1}: train {t}, held-out {h} ({p} churners)" for i, (t, h, p) in enumerate(fold_sizes)) + ".\n")
    a("## 3. Features\n")
    a(f"- **Primary raw features ({len(PRIMARY_RAW)}):** " + ", ".join(f"`{c}`" for c in PRIMARY_RAW) + ".")
    a("- **Excluded from primary:** `Status` (timing/definition unknown; sensitivity variant only), `Customer Value` (unknown formula; reconstructable from other columns, R² = 0.99 in Day 1), `Age` (one-to-one recode of `Age Group`).")
    a("- **Treatment:** `Charge Amount`, `Age Group` = ordinal bands kept as ordered integers (not currency / not one-hot); `Tariff Plan`, `Complains` = categorical/binary (one-hot, drop-if-binary); skewed usage counts → median-impute, `log1p`, then standardise (logistic regression only; trees skip scaling).")
    a("- **Engineered features** (row-wise, stateless, built only from the same customer's month 1–9 columns; none touches the target, cross-row statistics, or any excluded field):\n")
    a("| Feature | Definition | Why leakage-safe |\n|---|---|---|")
    a("| `avg_call_seconds` | Seconds of Use / Frequency of use (0 if no calls) | Ratio of two month 1–9 aggregates of one customer |")
    a("| `call_failure_rate` | Call Failure / (Frequency of use + 1) | Same; +1 avoids division by zero |")
    a("| `sms_to_call_ratio` | Frequency of SMS / (Frequency of use + 1) | Same |")
    a("| `distinct_numbers_per_call` | Distinct Called Numbers / (Frequency of use + 1) | Same; Day 1 found 120 rows where distinct numbers exceed calls, so values above 1 occur |")
    a("| `no_voice_usage` | 1 if Seconds of Use = 0 | Threshold on one month 1–9 column; Day 1 found 0 rows with 0 seconds but calls > 0 |\n")
    a("All fitted steps (imputers, one-hot encoder, scalers) sit inside the scikit-learn `Pipeline`, so they are fitted on training data only: on the training split for validation scoring, and on training folds only inside CV. The raw data has no missing values; imputers are present as a guard for future data and are no-ops here.\n")
    a("## 4. Models\n")
    a("Fixed, untuned baseline settings (hyperparameter tuning is Day 3). `class_weight='balanced'` is used for the three real models to counter the minority class; this shifts predicted probabilities, so they are **not calibrated** (calibration is Day 3).\n")
    a("| Model | Settings |\n|---|---|")
    for mname, (est, _) in MODELS.items():
        keep = {k: v for k, v in est.get_params(deep=False).items() if v is not None and v != "deprecated" and k not in ("n_jobs", "verbose", "warm_start", "monotonic_cst", "categorical_features", "interaction_cst", "scoring", "tol", "validation_fraction", "n_iter_no_change", "max_bins", "max_depth", "max_features", "constant", "quantile")}
        a(f"| {mname} | `{json.dumps(keep, default=str, sort_keys=True)}` |")
    a("")
    a("## 5. Metric note: why PR-AUC\n")
    a(f"Churn is the minority class ({P(bi['dedup_churn_rate'])} of deduplicated rows). Accuracy is uninformative (always predicting no churn is ~{P(1-bi['dedup_churn_rate'])} accurate). ROC-AUC can look good while precision on the minority class is poor. **PR-AUC (average precision) is the headline metric**; its chance level equals the positive rate ({P(bi['val_churn_rate'])} on validation, {P(bi['train_churn_rate'])} on train), so it must be read against that number, not against 0.5. Precision, recall, F1 and confusion matrices use a fixed threshold of {THRESHOLD}.\n")

    def res_table(df, with_std):
        rows = []
        for (v, m), r in df.iterrows():
            row = {"variant": v, "model": m}
            for k in METRICS:
                row[k] = f"{r[k]:.3f} ± {r[k+'_std']:.3f}" if with_std else f"{r[k]:.3f}"
            rows.append(row)
        return pd.DataFrame(rows).set_index("variant")

    a("## 6. Results — validation split (scored once)\n")
    a(f"n = {bi['n_val']}, churners = {int(round(bi['val_churn_rate']*bi['n_val']))} ({P(bi['val_churn_rate'])}); chance-level PR-AUC = {bi['val_churn_rate']:.3f}.\n")
    a(md_table(res_table(val, False)) + "\n")
    a(f"## 7. Results — {CV_FOLDS}-fold stratified group CV on the training split (mean ± std over folds)\n")
    a(f"n = {bi['n_train']}; chance-level PR-AUC = {bi['train_churn_rate']:.3f}.\n")
    a(md_table(res_table(cvm, True)) + "\n")
    a("## 8. Confusion matrices (threshold 0.5; rows = actual, columns = predicted)\n")
    a("Validation (one fit on the full training split). CV matrices are summed over the 5 held-out folds of the training split.\n")
    for scope, df, label in [("validation", val, "Validation"), ("cv", cvm, "CV (summed out-of-fold)")]:
        a(f"**{label}**\n")
        a("| variant | model | TN | FP | FN | TP |\n|---|---|---|---|---|---|")
        for (v, m), r in df.iterrows():
            a(f"| {v} | {m} | {r.tn} | {r.fp} | {r.fn} | {r.tp} |")
        a("")
    a("## 9. Reading the results\n")
    prim = val.loc["primary"].drop(index="Majority-class (prior) reference")
    best = prim["pr_auc"].idxmax()
    a(f"- **Best primary model on validation by PR-AUC:** {best} ({prim.loc[best,'pr_auc']:.3f} vs chance {bi['val_churn_rate']:.3f}; ROC-AUC {prim.loc[best,'roc_auc']:.3f}). Validation PR-AUC by model (primary): " + ", ".join(f"{m} {r['pr_auc']:.3f}" for m, r in prim.iterrows()) + ".")
    a(f"- **Majority-class reference** (primary): ROC-AUC {val.loc[('primary','Majority-class (prior) reference'),'roc_auc']:.3f}, PR-AUC {val.loc[('primary','Majority-class (prior) reference'),'pr_auc']:.3f}, recall {val.loc[('primary','Majority-class (prior) reference'),'recall']:.3f}.")
    rf_p = val.loc[("primary", "Random forest")]; rf_cv = cvm.loc[("primary", "Random forest")]
    a(f"- **Remeasured random forest (after deduplication, leakage-field removal, group-aware split):** CV ROC-AUC {rf_cv['roc_auc']:.3f} ± {rf_cv['roc_auc_std']:.3f}, validation ROC-AUC {rf_p['roc_auc']:.3f}. "
      f"The Day 1 exploratory figure was {day1_auc:.3f} (all 13 features, duplicates retained, random stratified CV, a different protocol). The exploratory number was **not** a model result, and this remeasurement is the figure to cite for the primary configuration. It is still very high: removing `Status`, `Customer Value` and `Age` and deduplicating did not bring it down much, so the strong separation comes from the remaining features (Day 1 §6: e.g. 0 churners among top-quartile-usage customers, 83.0% churn among complainers), not from the excluded fields. That is signal in this dataset, not proof of absence of other leakage, and it is an in-distribution estimate with no time-based validation. No model or setting was changed after viewing validation results.")
    d = []
    for m in ["Logistic regression", "Random forest", "Gradient boosting (HistGradientBoosting)"]:
        d.append(f"{m}: val PR-AUC {val.loc[('primary',m),'pr_auc']:.3f} → {val.loc[('sensitivity (+Status)',m),'pr_auc']:.3f}, val ROC-AUC {val.loc[('primary',m),'roc_auc']:.3f} → {val.loc[('sensitivity (+Status)',m),'roc_auc']:.3f}")
    a("- **Sensitivity variant (adds `Status`) vs primary:** " + "; ".join(d) + ". Differences of this size on a validation split with this few churners are within what split noise could produce; compare with the CV standard deviations in §7 before reading anything into them.")
    gaps = []
    for m in ["Logistic regression", "Random forest", "Gradient boosting (HistGradientBoosting)"]:
        gaps.append(f"{m} {cvm.loc[('primary',m),'pr_auc']:.3f} vs {val.loc[('primary',m),'pr_auc']:.3f}")
    a("- **CV vs validation PR-AUC (primary):** " + "; ".join(gaps) + ". Validation is below the CV mean for every model; the gap exceeds the CV fold standard deviation for " + (", ".join(m for m in ["Logistic regression", "Random forest", "Gradient boosting (HistGradientBoosting)"] if cvm.loc[('primary', m), 'pr_auc'] - val.loc[('primary', m), 'pr_auc'] > cvm.loc[('primary', m), 'pr_auc_std']) or "none of them") + ". With one validation split of this size, treat the model ranking as indicative only; Day 3 repeats CV before choosing.\n")
    a("## 10. Limitations\n")
    a("- **Excluded leakage-risk fields.** `Status`, `Customer Value` and `Age` are absent from the primary model by design (Day 1). The sensitivity variant adds back only `Status`, and is labeled as such everywhere. Excluding `Status` is a conservative choice pending confirmation of when it was recorded, not proof of a leak.")
    a("- **No timestamps, no customer IDs.** A time-based split is impossible, so every number is an in-distribution estimate, not a forward-in-time one. Identical feature vectors are grouped as the best available proxy for “same customer”; near-duplicates are not detected.")
    a("- **Conflicting labels.** Identical feature vectors with different labels are retained as genuine label noise (see §2 for counts), which caps attainable performance.")
    a(f"- **Small positive counts.** Validation has {bi['n_val']} rows and {int(round(bi['val_churn_rate']*bi['n_val']))} churners (training: {int(round(bi['train_churn_rate']*bi['n_train']))}); metrics have non-trivial sampling error. Group-stratified splits are approximately, not exactly, stratified.")
    a("- **Untuned, uncalibrated, fixed-threshold.** Baselines use default-style hyperparameters, `class_weight='balanced'` distorts probabilities, and the 0.5 threshold is arbitrary. None of this is a final model.")
    a("- **Test set untouched.** Final evaluation is deferred to Day 3, after model and threshold choices are frozen on train/validation only.")
    a("- **Public data, single telecom, observational.** Results do not transfer to any company's customers and carry no causal interpretation. The unverified assumption that every feature stops at month 9 (UCI documentation) still applies.\n")
    a("## 11. Handed to Day 3\n")
    a("Hyperparameter tuning inside group-aware CV, probability calibration, threshold selection by error cost and review capacity, error analysis by segment, a single final evaluation on the held-out test split, and a decision on whether the `Status` sensitivity variant should inform any reporting.\n")
    REPORT.write_text("\n".join(w))
    print(f"wrote {REPORT} and {EXPERIMENTS_CSV}")


if __name__ == "__main__":
    main()
