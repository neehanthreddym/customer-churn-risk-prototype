"""Day 1 data audit / EDA. Reads data/raw/, writes reports/day1_data_audit_eda.md
and reports/figures/*.png. Every number in the report is computed here.

Public UCI data (id=563, CC BY 4.0).
Run:  python src/eda.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import RAW_CSV, ROOT, TARGET, load_raw  # noqa: E402

SEED = 42
REPORT = ROOT / "reports" / "day1_data_audit_eda.md"
FIGS = ROOT / "reports" / "figures"
NUMERIC_COUNTS = ["Call Failure", "Subscription Length", "Seconds of Use", "Frequency of use",
                  "Frequency of SMS", "Distinct Called Numbers", "Customer Value", "Age"]


def md(df: pd.DataFrame, floatfmt="{:.4g}") -> str:
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for idx, r in df.iterrows():
        cells = [str(idx)] + [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def seg(df, col):
    g = df.groupby(col)[TARGET].agg(customers="count", churners="sum", churn_rate="mean")
    g["churn_rate"] = (g["churn_rate"] * 100).round(2).astype(str) + "%"
    return g


def cv_scores(X, y, model):
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    p = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    return roc_auc_score(y, p), average_precision_score(y, p)


def prep_features(df):
    """Modeling view (in memory only): binary recodes, ordinals kept as integers."""
    X = df.drop(columns=[TARGET]).copy()
    X["Tariff Plan"] = X["Tariff Plan"] - 1      # 1 PAYG,2 contract -> 0/1
    X["Status"] = X["Status"] - 1                # 1 active,2 non-active -> 0/1
    return X


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    df = raw.copy()
    y = df[TARGET]
    n, k = df.shape
    n_churn = int(y.sum())
    churn_rate = y.mean()
    out = []
    w = out.append

    # ---------- structure ----------
    dup_mask = df.duplicated(keep="first")
    n_dup = int(dup_mask.sum())
    dup_all = df[df.duplicated(keep=False)]
    # do duplicate groups ever disagree on the label?
    feat_cols = [c for c in df.columns if c != TARGET]
    dup_label_conflict = int((df.groupby(feat_cols)[TARGET].nunique() > 1).sum())
    dedup = df.drop_duplicates().reset_index(drop=True)
    dtypes = df.dtypes.astype(str).value_counts().to_dict()
    n_missing = int(df.isna().sum().sum())

    # ---------- outliers (IQR 1.5x) ----------
    rows = []
    for c in NUMERIC_COUNTS + ["Charge Amount"]:
        s = df[c]
        q1, q3 = s.quantile([.25, .75])
        iqr = q3 - q1
        hi = int((s > q3 + 1.5 * iqr).sum()); lo = int((s < q1 - 1.5 * iqr).sum())
        rows.append({"column": c, "min": s.min(), "p25": q1, "median": s.median(), "p75": q3,
                     "p99": s.quantile(.99), "max": s.max(), "mean": s.mean(), "std": s.std(),
                     "skew": s.skew(), "IQR outliers (low/high)": f"{lo}/{hi}", "outlier %": round(100 * (hi + lo) / n, 1)})
    dist = pd.DataFrame(rows).set_index("column")

    card = pd.DataFrame({"unique": df.nunique(), "min": df.min(), "max": df.max()})
    card.index.name = "column"

    # ---------- consistency checks ----------
    age_map = df.groupby("Age Group")["Age"].agg(["min", "max", "nunique"])
    age_is_recode = bool((age_map["nunique"] == 1).all())
    chg_max = int(df["Charge Amount"].max())
    sec0_freq_pos = int(((df["Seconds of Use"] == 0) & (df["Frequency of use"] > 0)).sum())
    sec_pos_freq0 = int(((df["Seconds of Use"] > 0) & (df["Frequency of use"] == 0)).sum())
    zero_use = df["Seconds of Use"] == 0
    cv_zero = df["Customer Value"] == 0
    distinct_gt_freq = int((df["Distinct Called Numbers"] > df["Frequency of use"]).sum())
    sublen_min = int(df["Subscription Length"].min()); sublen_max = int(df["Subscription Length"].max())

    # ---------- segments ----------
    df_seg = df.copy()
    df_seg["Subscription Length (tertile)"] = pd.qcut(df["Subscription Length"], 3, duplicates="drop").astype(str)
    df_seg["Seconds of Use (quartile)"] = pd.qcut(df["Seconds of Use"], 4, duplicates="drop").astype(str)
    df_seg["Zero seconds of use"] = np.where(zero_use, "yes", "no")
    df_seg["Charge Amount band"] = pd.cut(df["Charge Amount"], [-1, 0, 1, 3, 10], labels=["0", "1", "2-3", "4-10"]).astype(str)
    df_seg["Complains x Status"] = df["Complains"].astype(str) + " / " + df["Status"].astype(str)
    segs = {c: seg(df_seg, c) for c in ["Status", "Complains", "Tariff Plan", "Age Group", "Charge Amount",
                                         "Charge Amount band", "Subscription Length (tertile)",
                                         "Seconds of Use (quartile)", "Zero seconds of use", "Complains x Status"]}

    # ---------- leakage: Status ----------
    ct = pd.crosstab(df["Status"], y)
    st_active_churn = ct.loc[1, 1] / ct.loc[1].sum()
    st_non_churn = ct.loc[2, 1] / ct.loc[2].sum()
    st_share_of_churners_nonactive = ct.loc[2, 1] / n_churn
    st_nonactive_n = int(ct.loc[2].sum())
    st_acc_rule = ((df["Status"] == 2).astype(int) == y).mean()  # 'non-active => churn' accuracy
    st_auc = roc_auc_score(y, df["Status"])
    st_corr = df["Status"].corr(y)
    # ---------- leakage: Customer Value ----------
    cv_auc = roc_auc_score(y, -df["Customer Value"])
    cv_corr = df["Customer Value"].corr(y)
    sp = df[["Customer Value", "Seconds of Use", "Frequency of use", "Frequency of SMS",
             "Distinct Called Numbers", "Subscription Length", "Charge Amount"]].corr(method="spearman")["Customer Value"].drop("Customer Value")
    usage = ["Seconds of Use", "Frequency of use", "Frequency of SMS", "Distinct Called Numbers"]
    cvX = StandardScaler().fit_transform(np.log1p(df[usage]))
    cv_r2_lin = cross_val_score(Ridge(1.0), cvX, df["Customer Value"], cv=5, scoring="r2").mean()
    cv_r2_rf = cross_val_score(RandomForestRegressor(200, random_state=SEED, n_jobs=-1),
                               df[usage + ["Subscription Length", "Charge Amount"]], df["Customer Value"], cv=5, scoring="r2").mean()
    cv_by_churn = df.groupby(TARGET)["Customer Value"].agg(["mean", "median"])

    # ---------- diagnostic: feature-set ablation ----------
    X_all = prep_features(df)
    Xd_all = prep_features(dedup); yd = dedup[TARGET]
    sets = {
        "all 13 features": [],
        "drop Status": ["Status"],
        "drop Customer Value": ["Customer Value"],
        "drop Status + Customer Value": ["Status", "Customer Value"],
        "drop Status + Customer Value + Age (recode of Age Group)": ["Status", "Customer Value", "Age"],
    }
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    rf = RandomForestClassifier(300, min_samples_leaf=5, random_state=SEED, n_jobs=-1, class_weight="balanced")
    abl = []
    for name, drop in sets.items():
        r = {"feature set": name}
        for tag, (X, yy) in {"full data": (X_all, y), "deduplicated": (Xd_all, yd)}.items():
            Xs = X.drop(columns=drop)
            for mname, m in {"LogReg": lr, "RandForest": rf}.items():
                auc, ap = cv_scores(Xs, yy, m)
                r[f"{mname} AUC ({tag})"] = round(auc, 3)
                if tag == "full data":
                    r[f"{mname} PR-AUC ({tag})"] = round(ap, 3)
        abl.append(r)
    abl = pd.DataFrame(abl).set_index("feature set")

    # ---------- correlations with target ----------
    corr_t = df.drop(columns=[TARGET]).corrwith(y).sort_values()
    corr_t.name = "Pearson r with Churn"

    # ---------- figures ----------
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    for a, c in zip(ax.ravel(), ["Status", "Complains", "Tariff Plan", "Age Group", "Charge Amount", "Subscription Length (tertile)"]):
        s = df_seg.groupby(c)[TARGET].mean() * 100
        s.plot.bar(ax=a, color="#3b6ea5"); a.set_title(f"Churn rate by {c}"); a.set_ylabel("% churn"); a.axhline(churn_rate * 100, color="red", ls="--", lw=1)
        a.tick_params(axis="x", rotation=30)
    plt.tight_layout(); plt.savefig(FIGS / "churn_rate_by_segment.png", dpi=110); plt.close()

    fig, ax = plt.subplots(2, 4, figsize=(16, 7))
    for a, c in zip(ax.ravel(), NUMERIC_COUNTS):
        sns.histplot(df[c], bins=40, ax=a, color="#3b6ea5"); a.set_title(c)
    plt.tight_layout(); plt.savefig(FIGS / "numeric_distributions.png", dpi=110); plt.close()

    fig, a = plt.subplots(figsize=(9, 7))
    sns.heatmap(df.corr(method="spearman"), annot=True, fmt=".2f", cmap="vlag", center=0, ax=a, annot_kws={"size": 7})
    a.set_title("Spearman correlation"); plt.tight_layout(); plt.savefig(FIGS / "correlation_heatmap.png", dpi=110); plt.close()

    # ---------- claims the narrative relies on (fail loudly if data changes) ----------
    assert n_missing == 0 and set(y.unique()) == {0, 1}
    assert age_is_recode, "Age is no longer a pure recode of Age Group; revise report text"

    P = lambda x: f"{100 * x:.1f}%"
    # ================= REPORT =================
    w("# Day 1 — Data Audit & EDA: Customer Churn-Risk Prototype\n")
    w("> **Public data, not company data.** UCI Machine Learning Repository, *Iranian Churn* (dataset 563), "
      "DOI [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z). License: the UCI dataset page lists CC BY 4.0; the ucimlrepo metadata `license` field was empty. "
      "Used for a supervisor-approved internal training prototype. "
      "All numbers below were computed by `src/eda.py` from `data/raw/iranian_churn_raw.csv`.\n")
    w("## 1. Reproduce\n")
    w("```bash\npython3 -m venv .venv && source .venv/bin/activate\npip install -r requirements.txt\n"
      "python src/fetch_data.py   # fetch_ucirepo(id=563) -> data/raw/ (untouched)\n"
      "python src/eda.py          # regenerates this report + reports/figures/*.png\n"
      "pip install -r requirements-dev.txt && pytest -q   # data sanity tests\n```\n")
    w(f"Fixed seed `{SEED}`; library versions are those installed from `requirements.txt` at run time "
      f"(pandas {pd.__version__}, numpy {np.__version__}).\n")

    w("## 2. Shape, target, and churn rate\n")
    w(f"- **Rows × columns:** {n:,} × {k} (13 features + 1 target `Churn`). One row per customer; **no customer ID and no timestamp column** is provided.")
    w(f"- **Target:** `Churn` (1 = churned, 0 = not churned), the customer's state at **month 12**. Per the UCI documentation, all features are aggregated over **months 1–9**, leaving a 3-month planning gap.")
    w(f"- **Churn rate:** {n_churn:,} churners / {n:,} = **{P(churn_rate)}** (non-churn {n-n_churn:,}, {P(1-churn_rate)}). Imbalance ≈ {(n-n_churn)/n_churn:.1f}:1. A majority-class predictor scores {P(1-churn_rate)} accuracy, so accuracy is not a useful metric; use ROC-AUC / PR-AUC / recall at a fixed review budget.\n")

    w("## 3. Data types, missing values, duplicates\n")
    w(f"- **dtypes:** {', '.join(f'{v} × {k_}' for k_, v in dtypes.items())}. Everything is numeric; only `Customer Value` is non-integer.")
    w(f"- **Missing values:** {n_missing} across all cells.")
    w(f"- **Exact duplicate rows:** {n_dup} extra copies ({P(n_dup/n)} of rows); {len(dup_all)} rows are members of a duplicated group. "
      f"Duplicated feature vectors with conflicting labels: {dup_label_conflict}. With no customer ID we cannot tell whether these are one customer repeated or different customers with identical aggregates. "
      f"Left in place, they can land on both sides of a random split and inflate validation scores (see §8 for the measured effect).")
    w(f"- Raw column names contain doubled spaces (e.g. `Call  Failure`); `src/data.py` normalises them in memory only. The raw file is unchanged.\n")

    w("## 4. Numeric distributions and outliers\n")
    w(md(dist.round(3)) + "\n")
    w("Outliers use the 1.5×IQR rule on the full data. They are **not** removed in Day 1; usage-type columns are heavily right-skewed (see skew column), so log/rank transforms or tree models are preferable to deleting tails.\n")
    w("![distributions](figures/numeric_distributions.png)\n")

    w("## 5. Categorical / ordinal cardinality and treatment\n")
    w(md(card) + "\n")
    w("| Column | Treatment | Evidence |\n|---|---|---|")
    w(f"| Charge Amount | **Ordinal band** (not a currency amount) | {int(df['Charge Amount'].nunique())} distinct values, min 0, max **{chg_max}**. The UCI description says 0–9; the data reaches {chg_max} ({int((df['Charge Amount']==chg_max).sum())} rows). Documentation/data mismatch to confirm. |")
    w(f"| Age Group | **Ordinal band** (1 younger → 5 older) | {df['Age Group'].nunique()} levels |")
    w(f"| Tariff Plan | **Categorical/binary** (1 = pay-as-you-go, 2 = contractual) | {df['Tariff Plan'].nunique()} levels; not an ordering |")
    w(f"| Complains | **Binary** (0/1) | {df['Complains'].nunique()} levels |")
    w(f"| Status | **Binary** (1 active, 2 non-active) | {df['Status'].nunique()} levels |")
    w(f"| Age | numeric in name only | **{df['Age'].nunique()} distinct values** ({sorted(df['Age'].unique().tolist())}); each Age Group maps to exactly one Age ({'; '.join(f'group {g} → {int(r["min"])}' for g, r in age_map.iterrows())}). `Age` is a **pure recode of `Age Group`** → redundant, not an independent signal. |\n")

    w("## 6. Churn rate by segment\n")
    w(f"Overall churn = {P(churn_rate)}. Small segments (n < 100) are noisy; do not over-read them.\n")
    for name, t in segs.items():
        w(f"**{name}**\n"); w(md(t) + "\n")
    w("![segments](figures/churn_rate_by_segment.png)\n")
    w("Pearson correlation of each feature with `Churn` (ordinal/binary columns treated as integers, indicative only):\n")
    w(md(corr_t.round(3).to_frame()) + "\n")

    w("## 7. Leakage assessment\n")
    w("### 7a. `Status` (1 = active, 2 = non-active)\n")
    w(md(pd.DataFrame({"churn=0": ct[0], "churn=1": ct[1]}).rename(index={1: "1 active", 2: "2 non-active"}).rename_axis("Status")) + "\n")
    w(f"- Churn rate: **{P(st_active_churn)}** among active vs **{P(st_non_churn)}** among non-active ({st_nonactive_n} customers). Correlation with label r = {st_corr:.3f}; single-feature ROC-AUC = {st_auc:.3f}.")
    w(f"- {P(st_share_of_churners_nonactive)} of churners are non-active, but only {P(st_non_churn)} of non-active customers churn; the rule “non-active ⇒ churn” is {P(st_acc_rule)} accurate vs {P(1-churn_rate)} for always-predict-0.")
    w("- **Measured conclusion:** `Status` does **not** nearly encode the label in this data — it is a strong but far-from-deterministic signal. The concern is therefore not an exact copy of `Churn` but **definition/timing**: the dataset does not say when `Status` was recorded or how “non-active” is defined. If it reflects the customer already being disconnected/suspended (i.e. post-decision state) it is effectively an early outcome, and it would not be available (or would be trivially ‘already churning’) at scoring time.")
    w("- **Recommendation: DROP from the primary model; keep as a labeled sensitivity variant** until the data owner confirms `Status` is a month-≤9 state known at scoring time. Rationale: the whole purpose of a churn-*risk* score is to flag customers who are still active and have not yet decided to leave; a model leaning on an activity-state flag may mostly re-identify customers who have already lapsed (hypothesis — the data cannot confirm it). UCI documents all features as month 1–9 aggregates, so `Status` may well be valid at scoring time; the drop is a conservative choice pending confirmation, not a proven leak. §8 quantifies how much predictive power is at stake.\n")

    w("### 7b. `Customer Value` (calculated field, formula unknown)\n")
    w(f"- Single-feature ROC-AUC (lower value ⇒ churn) = {cv_auc:.3f}; r with label = {cv_corr:.3f}. Mean (median) by outcome: churn=0 {cv_by_churn.loc[0,'mean']:.1f} ({cv_by_churn.loc[0,'median']:.1f}), churn=1 {cv_by_churn.loc[1,'mean']:.1f} ({cv_by_churn.loc[1,'median']:.1f}).")
    w(f"- Spearman with other columns: " + ", ".join(f"{i} {v:.2f}" for i, v in sp.items()) + ".")
    w(f"- Cross-validated R² for reconstructing it from other columns: ridge on log-usage = {cv_r2_lin:.2f}; random forest on usage + subscription length + charge band = {cv_r2_rf:.2f}. A non-linear function of the other columns reproduces it almost exactly, i.e. it is (nearly) a deterministic function of columns we already have — consistent with a computed field built from usage/tenure/charge, and evidence that it adds no independent information.")
    w(f"- {int(cv_zero.sum())} rows have Customer Value = 0; {int((cv_zero & zero_use).sum())} of those also have 0 seconds of use (and {int(zero_use.sum())} rows have 0 seconds in total).")
    w("- **Measured conclusion:** it behaves like a usage/revenue composite and carries almost nothing beyond its inputs (§8: dropping it changes AUC by about zero). That makes direct label leakage unlikely, since a column rebuilt almost exactly from month 1–9 features is unlikely to contain much of the month-12 outcome — but it is not proof. The formula is unknown, so we cannot rule out that it embeds post-month-9 information; we can test redundancy, not provenance.")
    w("- **Recommendation: DROP from the primary model** (unknown provenance, and redundant with the raw columns, so dropping costs ≈ nothing in §8). Revisit only if the data owner documents the formula and its time window; it may then be reused as a business-value *weight* for prioritising outreach rather than as a predictor.\n")

    w("## 8. Diagnostic: how much do the flagged columns matter? (not a model deliverable)\n")
    w(f"5-fold stratified CV, seed {SEED}, class-balanced LogReg (standardised) and RandomForest (300 trees, min_samples_leaf=5). `Tariff Plan` and `Status` recoded to 0/1; ordinals left as integers. “Deduplicated” = the {len(dedup):,} unique rows. This is a leakage probe only, with no tuning and no time-based split.\n")
    w(md(abl) + "\n")
    base = abl.loc["all 13 features"]; ns = abl.loc["drop Status"]; nc = abl.loc["drop Customer Value"]
    w(f"- Dropping `Status` changes RandForest ROC-AUC (full data) {base['RandForest AUC (full data)']:.3f} → {ns['RandForest AUC (full data)']:.3f}; dropping `Customer Value` changes it {base['RandForest AUC (full data)']:.3f} → {nc['RandForest AUC (full data)']:.3f}.")
    d_lr = (abl["LogReg AUC (full data)"] - abl["LogReg AUC (deduplicated)"]).mean()
    d_rf = (abl["RandForest AUC (full data)"] - abl["RandForest AUC (deduplicated)"]).mean()
    w(f"- Duplicates: averaged over the five feature sets, full-data AUC exceeds deduplicated AUC by {d_lr:.3f} (LogReg) and {d_rf:.3f} (RandForest). Measured inflation is small in this dataset, but dedup/grouping is still the safer default.")
    top_q = segs["Seconds of Use (quartile)"].iloc[-1]
    w(f"- RandForest ROC-AUC ≈ {base['RandForest AUC (full data)']:.2f} is very high for churn. Part of the reason is visible in §6: the top Seconds-of-Use quartile has {int(top_q['churners'])} churners out of {int(top_q['customers'])}, and `Complains`/`Status` combinations separate strongly. That is signal in the data, not proof of leakage, but treat headline scores on this dataset as optimistic.")
    w("- Interpret with care: a small AUC change after dropping a column means the information is mostly recoverable from other columns, which supports dropping; it does not prove either column is leak-free.\n")

    w("## 9. Data-quality issues\n")
    w(f"1. **{n_dup} exact duplicate rows ({P(n_dup/n)})**, no ID to resolve them (§3).")
    w(f"2. **`Age` is a recode of `Age Group`** (only {df['Age'].nunique()} distinct ages) — redundant; false precision if treated as continuous. Its IQR-outlier share in §4 is meaningless for the same reason.")
    w(f"3. **`Charge Amount` reaches {chg_max}** although documentation states 0–9.")
    w(f"4. **Zero-usage rows:** {int(zero_use.sum())} customers ({P(zero_use.mean())}) have 0 seconds of use (churn rate {P(df.loc[zero_use, TARGET].mean())} vs {P(df.loc[~zero_use, TARGET].mean())} otherwise). Consistency: {sec0_freq_pos} rows with 0 seconds but calls > 0; {sec_pos_freq0} rows with seconds > 0 but 0 calls. Inactivity is itself a churn signal, not necessarily an error.")
    w(f"5. **`Distinct Called Numbers` > `Frequency of use`** in {distinct_gt_freq} rows — plausible only if the field counts more than voice calls; definition unclear.")
    w(f"6. **Skewed counts** with long tails (§4); some columns have IQR outliers over 10% of rows.")
    w(f"7. **Segment sparsity:** Age Group 1 (n={int((df['Age Group']==1).sum())}) and 5 (n={int((df['Age Group']==5).sum())}) and Charge Amount ≥ 5 have very few churners; rates there are unstable.")
    w("8. Documentation gaps: `Customer Value` formula, `Status` definition and timing, units of `Seconds of Use`, whether `Subscription Length` is as of month 9 or month 12.\n")

    w("## 10. Modeling risks\n")
    w("- **No time-based split is possible:** there are no timestamps, one snapshot per customer. Use stratified (ideally group-aware/deduplicated) splits and say plainly that results are not a forward-in-time estimate.")
    w("- **Window design:** features are months 1–9, label is month 12 (3-month gap). That is a reasonable ‘score at month 9, outcome at month 12’ setup, *only if* every feature really stops at month 9. Columns like `Status`, `Subscription Length` and `Customer Value` are not guaranteed to.")
    w(f"- **Imbalance** ({P(churn_rate)} positive): use PR-AUC, recall@k, calibration; avoid accuracy.")
    w("- **Complaints dominate:** `Complains` has the highest correlation with the label (§6) and is binary; check whether complaint timing precedes or follows the decision to leave (not knowable here).")
    w("- **Duplicates across folds** can inflate scores (small measured effect, §8) → dedupe or group before splitting.")
    w("- **Generalisation:** this is one Iranian telco, anonymised public data; do not read thresholds or effect sizes as applicable to any company data.")
    w("- **Ordinal vs categorical encodings:** keep `Charge Amount` / `Age Group` as ordered integers; one-hot `Tariff Plan`/`Status` as 0/1 flags.\n")

    w("## 11. Recommended feature decisions (Day 2 input)\n")
    w("| Feature | Decision | Reason |\n|---|---|---|")
    w("| Status | **Drop** from primary; sensitivity variant only | Timing/definition unknown; measured strong but non-deterministic signal (§7a) |")
    w("| Customer Value | **Drop** from primary | Unknown formula; largely explained by usage columns (§7b) |")
    w("| Age | **Drop** | Pure recode of Age Group |")
    w("| Charge Amount, Age Group | Keep as ordinal | §5 |")
    w("| Tariff Plan, Complains | Keep as binary/categorical | §5 |")
    w("| Call Failure, Subscription Length, Seconds of Use, Frequency of use, Frequency of SMS, Distinct Called Numbers | Keep | Month 1–9 aggregates; log/rank transform skewed ones |\n")

    w("## 12. Decisions carried into Day 2\n")
    w("- The **primary model excludes `Status`, `Customer Value`, and `Age`**.")
    w("- **`Status` returns only in a clearly labeled sensitivity variant**, never in the primary model.")
    w(f"- **Exact duplicate rows will be removed before the primary train/validation/test split**, so identical rows cannot appear across splits. Day 2 will report the deduplicated row count and churn rate (for reference, this audit measured {len(dedup):,} unique rows and a {P(dedup[TARGET].mean())} churn rate on them; Day 2 must recompute and confirm). {dup_label_conflict} duplicated feature vectors carry conflicting labels, so the dedup rule for those groups must be stated explicitly.")
    w(f"- The **≈{base['RandForest AUC (full data)']:.2f} random-forest ROC-AUC is exploratory and potentially optimistic** until remeasured after deduplication and leakage-field removal.\n")

    w("![correlation](figures/correlation_heatmap.png)\n")
    REPORT.write_text("\n".join(out))
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
