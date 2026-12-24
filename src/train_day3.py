"""Day 3: repeated group-aware CV -> bounded tuning -> calibration -> capacity/threshold and
error analysis (training + validation only) -> LOCK -> final test evaluation -> save.

Run:  python src/train_day3.py --no-test   # rebuild models/churn_model.joblib only
      python src/train_day3.py             # full run: also scores the test set, rewrites reports
--no-test repeats every selection step on train/validation, saves the artifact, and checks that the
rebuilt threshold and validation metrics match models/model_metadata.json. It never scores the
test split and writes no report, metrics, figure or metadata-JSON file; the test metrics stored in
the rebuilt artifact are copied from the recorded metadata.
The test rows are not touched by any step before `evaluate_test`, which only reads the locked
model and threshold. Nothing computed there feeds back into selection.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import evaluation as ev  # noqa: E402
from src.data import ROOT, TARGET, load_raw  # noqa: E402
from src.features import build_pipeline  # noqa: E402
from src.scoring import ARTIFACT_PATH  # noqa: E402

METADATA_PATH = ARTIFACT_PATH.parent / "model_metadata.json"
_TEST_SCORED = False
from src.splits import PRIMARY_RAW, SEED, add_group_ids, deduplicate, make_split  # noqa: E402

REPORTS = ROOT / "reports"
MODEL_VERSION = "1.0.0"
CV_SPLITS = 5
CV_SEEDS = [42, 43, 44, 45, 46]
# Prototype-default operating rule, chosen from VALIDATION evidence only (report section 4):
# the score of the last customer in the validation top-20% queue, applied as a fixed threshold.
OPERATING_PCT = 0.20

LR, RF, HGB = "Logistic regression", "Random forest", "HistGradientBoosting"


def estimator(family: str, **kw):
    if family == LR:
        return LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED)
    if family == RF:
        p = {"n_estimators": 300, "min_samples_leaf": 5, "class_weight": "balanced", **kw}
        return RandomForestClassifier(random_state=SEED, n_jobs=-1, **p)
    p = {"max_iter": 200, "learning_rate": 0.1, "max_leaf_nodes": 15, "min_samples_leaf": 20,
         "l2_regularization": 1.0, "class_weight": "balanced", **kw}
    return HistGradientBoostingClassifier(early_stopping=False, random_state=SEED, **p)


def pipeline(family: str, params: dict):
    return build_pipeline(estimator(family, **params), "primary", scale=(family == LR))


GRIDS = {
    HGB: {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [7, 15, 31], "max_iter": [200, 400],
          "class_weight": ["balanced", None]},
    RF: {"min_samples_leaf": [2, 5, 10], "class_weight": ["balanced", None]},
}


def group_folds(y, groups, seed, n_splits=CV_SPLITS):
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(cv.split(np.zeros(len(y)), y, groups))
    for a, b in folds:
        assert not (set(groups[a]) & set(groups[b])), "group overlap inside a CV fold"
    assert sorted(np.concatenate([b for _, b in folds])) == list(range(len(y)))
    return folds


def cv_run(family, params, X, y, repeats) -> pd.DataFrame:
    rows = []
    for seed, folds in repeats.items():
        for k, (a, b) in enumerate(folds):
            p = pipeline(family, params).fit(X.iloc[a], y[a]).predict_proba(X.iloc[b])[:, 1]
            rows.append({"seed": seed, "fold": k, "pr_auc": average_precision_score(y[b], p),
                         "roc_auc": roc_auc_score(y[b], p)})
    return pd.DataFrame(rows)


def cv_summary(df: pd.DataFrame) -> dict:
    per_repeat = df.groupby("seed")[["pr_auc", "roc_auc"]].mean()
    return {f"{m}_{s}": float(v) for m in ["pr_auc", "roc_auc"] for s, v in
            [("mean", df[m].mean()), ("std", df[m].std(ddof=1)), ("std_of_repeat_means", per_repeat[m].std(ddof=1))]}


def fit_model(family, params, method, X, y, groups):
    """Fit on the given training data only. Calibrators are fitted by group-aware CV inside it."""
    if method == "uncalibrated":
        return pipeline(family, params).fit(X, y)
    inner = group_folds(y, groups, SEED)
    return CalibratedClassifierCV(pipeline(family, params), method=method, cv=inner, ensemble=False).fit(X, y)


def segments_for(frame, train):
    def cut(col, qs):
        edges = np.unique(train[col].quantile(qs).to_numpy())
        labels = [f"Q{i+1}" for i in range(len(edges) + 1)]
        return pd.Series(np.array(labels)[np.searchsorted(edges, frame[col].to_numpy(), side="left")], index=frame.index)

    return {
        "Complains": frame["Complains"], "Tariff Plan": frame["Tariff Plan"], "Age Group": frame["Age Group"],
        "Charge Amount band": pd.cut(frame["Charge Amount"], [-1, 0, 1, 3, 10], labels=["0", "1", "2-3", "4-10"]).astype(str),
        "Usage level (seconds, train quartile)": cut("Seconds of Use", [0.25, 0.5, 0.75]),
        "Subscription length (train tertile)": cut("Subscription Length", [1 / 3, 2 / 3]),
    }


def load_split():
    dedup = deduplicate(load_raw())
    groups = add_group_ids(dedup, PRIMARY_RAW)
    split = make_split(dedup, groups, SEED)
    saved = pd.read_csv(ROOT / "data" / "processed" / "split_assignments.csv")
    assert (saved.raw_row_id.to_numpy() == dedup.index.to_numpy()).all() and (saved.split.to_numpy() == split.to_numpy()).all(), \
        "saved split assignments differ from the recomputed split - stop"
    for a, b in itertools.combinations(["train", "val", "test"], 2):
        assert not (set(groups[split == a]) & set(groups[split == b])), f"group overlap {a}/{b}"
    return dedup, groups, split


def select(write_outputs: bool = True) -> tuple[dict, object]:
    """Steps 1-5: uses ONLY the train and validation rows. Writes CSVs/figure only if write_outputs."""
    dedup, groups, split = load_split()
    tr, va = dedup[split == "train"], dedup[split == "val"]
    Xtr, ytr, gtr = tr[PRIMARY_RAW], tr[TARGET].to_numpy(), groups[split == "train"].to_numpy()
    Xva, yva = va[PRIMARY_RAW], va[TARGET].to_numpy()
    R = {"n_train": len(tr), "n_val": len(va), "train_churners": int(ytr.sum()), "val_churners": int(yva.sum())}

    repeats = {s: group_folds(ytr, gtr, s) for s in CV_SEEDS}
    fold_of = [tuple(int(i) for i in repeats[s][0][1]) for s in CV_SEEDS]
    assert len(set(fold_of)) == len(CV_SEEDS), "repeated CV is not actually repeating"

    # 1. repeated CV, Day 2 settings
    per_fold, summary = [], {}
    for fam in [LR, RF, HGB]:
        d = cv_run(fam, {}, Xtr, ytr, repeats)
        summary[fam] = cv_summary(d); per_fold.append(d.assign(model=fam))
        print("CV", fam, round(summary[fam]["pr_auc_mean"], 3), flush=True)
    R["repeated_cv"] = summary
    if write_outputs:
        pd.concat(per_fold)[["model", "seed", "fold", "pr_auc", "roc_auc"]].to_csv(REPORTS / "day3_repeated_cv.csv", index=False)

    # 2. bounded tuning of the two leading families
    leaders = sorted(summary, key=lambda f: -summary[f]["pr_auc_mean"])[:2]
    assert set(leaders) <= set(GRIDS), f"no grid defined for leaders {leaders}"
    records = []
    for fam in leaders:
        for values in itertools.product(*GRIDS[fam].values()):
            params = dict(zip(GRIDS[fam], values))
            records.append({"model": fam, "params": json.dumps(params, sort_keys=True),
                            **cv_summary(cv_run(fam, params, Xtr, ytr, repeats))})
        print("tuned", fam, flush=True)
    tun = pd.DataFrame(records).sort_values("pr_auc_mean", ascending=False, kind="stable").reset_index(drop=True)
    tun.insert(0, "rank", tun.index + 1)
    if write_outputs:
        tun.to_csv(REPORTS / "day3_tuning.csv", index=False)
    best_family, best_params = tun.loc[0, "model"], json.loads(tun.loc[0, "params"])
    R.update(leaders=leaders, n_configs=len(tun), best_family=best_family, best_params=best_params,
             tuning_top=tun.head(8).to_dict("records"),
             tuning_best_by_family={f: tun[tun.model == f].iloc[0].to_dict() for f in leaders})

    # 3. calibration (fit on train only, compared on validation)
    methods = ["uncalibrated", "sigmoid", "isotonic"]
    models = {m: fit_model(best_family, best_params, m, Xtr, ytr, gtr) for m in methods}
    scores = {m: models[m].predict_proba(Xva)[:, 1] for m in methods}
    R["calibration"] = {m: ev.probability_metrics(yva, scores[m]) for m in methods}
    R["reliability"] = {m: ev.reliability_table(yva, scores[m]).to_dict("records") for m in methods}
    base = R["calibration"]["uncalibrated"]
    rng_ci = {}
    for m in methods[1:]:
        diff = {}
        for name, f in [("brier", brier_score_loss), ("log_loss", lambda a, b: log_loss(a, b, labels=[0, 1]))]:
            rng = np.random.default_rng(SEED); vals = []
            for _ in range(2000):
                i = rng.integers(0, len(yva), len(yva))
                vals.append(f(yva[i], scores[m][i]) - f(yva[i], scores["uncalibrated"][i]))
            diff[name] = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
        rng_ci[m] = diff
    R["calibration_diff_ci"] = rng_ci
    # pre-stated rule: adopt a calibrator only if it improves BOTH Brier and log loss
    better = [m for m in methods[1:] if R["calibration"][m]["brier"] < base["brier"] and R["calibration"][m]["log_loss"] < base["log_loss"]]
    chosen = min(better, key=lambda m: R["calibration"][m]["brier"]) if better else "uncalibrated"
    R["calibration_chosen"] = chosen
    model, pva = models[chosen], scores[chosen]
    if write_outputs:
        plot_reliability(yva, scores)

    # 4. capacity and thresholds (validation)
    ids = va.index.to_numpy()
    R["val_metrics"] = ev.probability_metrics(yva, pva)
    R["val_capacity"] = [ev.ranked_queue(yva, pva, ids, q) for q in ev.CAPACITY_PCTS]
    op = R["val_capacity"][ev.CAPACITY_PCTS.index(OPERATING_PCT)]
    threshold = op["score_at_nth"]
    R["threshold"] = threshold
    R["val_thresholds"] = [ev.threshold_metrics(yva, pva, t) for t in ev.THRESHOLDS]
    R["val_at_rule"] = ev.threshold_metrics(yva, pva, threshold)

    # 5. error analysis: validation, plus out-of-fold training predictions (more cases)
    oof = np.zeros(len(tr))
    for a, b in repeats[SEED]:
        m = fit_model(best_family, best_params, chosen, Xtr.iloc[a], ytr[a], gtr[a])
        oof[b] = m.predict_proba(Xtr.iloc[b])[:, 1]
    R["oof_at_rule"] = ev.threshold_metrics(ytr, oof, threshold)
    R["errors"] = {}
    profiles = ["Seconds of Use", "Frequency of use", "Frequency of SMS", "Distinct Called Numbers",
                "Subscription Length", "Call Failure", "Complains"]
    for label, frame, y, p in [("validation", va, yva, pva), ("train_oof", tr, ytr, oof)]:
        pred = (p >= threshold).astype(int)
        seg = ev.segment_errors(frame, y, pred, segments_for(frame, tr))
        groups_ = {"caught churners (TP)": (y == 1) & (pred == 1), "missed churners (FN)": (y == 1) & (pred == 0),
                   "false alarms (FP)": (y == 0) & (pred == 1), "correct non-churners (TN)": (y == 0) & (pred == 0)}
        prof = [{"group": g, "n": int(mask.sum()),
                 **{c: float(frame.loc[mask, c].mean() if c == "Complains" else frame.loc[mask, c].median()) if mask.any() else None
                    for c in profiles}} for g, mask in groups_.items()]
        R["errors"][label] = {"segments": seg.to_dict("records"), "profiles": prof}
    R["usage_edges"] = [float(v) for v in np.unique(tr["Seconds of Use"].quantile([.25, .5, .75]))]
    R["tenure_edges"] = [float(v) for v in np.unique(tr["Subscription Length"].quantile([1 / 3, 2 / 3]))]
    return R, model


def plot_reliability(y, scores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(2, 1, figsize=(7, 8), gridspec_kw={"height_ratios": [3, 1.3]})
    a.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    for m, p in scores.items():
        t = ev.reliability_table(y, p).dropna()
        a.plot(t["mean_score"], t["observed_rate"], "o-", label=m)
        b.hist(p, bins=ev.RELIABILITY_EDGES, histtype="step", lw=1.5, label=m)
    a.set_xlabel("mean score in bin"); a.set_ylabel("observed churn rate"); a.set_title("Reliability (validation)"); a.legend()
    b.set_yscale("log"); b.set_xlabel("score"); b.set_ylabel("count (log)")
    plt.tight_layout(); plt.savefig(REPORTS / "figures" / "day3_reliability.png", dpi=110); plt.close()


def build_artifact(R, model) -> dict:
    meta = {
        "model_version": MODEL_VERSION, "model_family": R["best_family"], "params": R["best_params"],
        "calibration": R["calibration_chosen"],
        "score_type": "uncalibrated score" if R["calibration_chosen"] == "uncalibrated" else f"{R['calibration_chosen']}-calibrated score",
        "features": PRIMARY_RAW, "excluded_fields": ["Status", "Customer Value", "Age"],
        "operating_rule": {"threshold": R["threshold"], "capacity_pct": OPERATING_PCT,
                           "description": f"prototype default: flag if score >= threshold (validation top-{int(OPERATING_PCT*100)}% cutoff); "
                                          "a real team must set N from contact capacity"},
        "training_date": date.today().isoformat(), "training_rows": R["n_train"],
        "dataset": {"name": "UCI Iranian Churn", "id": 563,
                    "doi": "10.24432/C5JW3Z", "license": "CC BY 4.0"},
        "versions": {"scikit-learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "evaluation_summary": {"repeated_cv": R["repeated_cv"][R["best_family"]] if not R["best_params"] else
                               {k: v for k, v in R["tuning_best_by_family"][R["best_family"]].items() if k.startswith(("pr_", "roc_"))},
                               "validation": R["val_metrics"]},
    }
    return {"model": model, "metadata": meta}


def evaluate_test(art: dict) -> dict:
    """Final test evaluation: locked model and threshold in, metrics out."""
    global _TEST_SCORED
    _TEST_SCORED = True
    dedup, _, split = load_split()
    te = dedup[split == "test"]
    y = te[TARGET].to_numpy()
    p = art["model"].predict_proba(te[art["metadata"]["features"]])[:, 1]
    t = art["metadata"]["operating_rule"]["threshold"]
    return {"n": len(te), "churners": int(y.sum()), "metrics": ev.probability_metrics(y, p),
            "pr_auc_ci": ev.bootstrap_ci(y, p, average_precision_score),
            "roc_auc_ci": ev.bootstrap_ci(y, p, roc_auc_score),
            "at_rule": ev.threshold_metrics(y, p, t),
            "capacity": [ev.ranked_queue(y, p, te.index.to_numpy(), q) for q in ev.CAPACITY_PCTS],
            "reliability": ev.reliability_table(y, p).to_dict("records")}


def rebuild(R, model) -> None:
    """--no-test: save the artifact without scoring the test split or writing any report file."""
    art = build_artifact(R, model)
    meta = art["metadata"]
    if METADATA_PATH.exists():
        rec = json.loads(METADATA_PATH.read_text())
        assert abs(rec["operating_rule"]["threshold"] - meta["operating_rule"]["threshold"]) < 1e-9, \
            "rebuilt threshold differs from the recorded one - the rebuilt model is not the evaluated model"
        for k, v in rec["evaluation_summary"]["validation"].items():
            assert abs(v - meta["evaluation_summary"]["validation"][k]) < 1e-9, f"validation {k} differs from the record"
        meta["evaluation_summary"]["test"] = rec["evaluation_summary"].get("test")
        meta["rebuild"] = {"rebuilt_on": meta["training_date"], "recorded_training_date": rec["training_date"],
                           "test_set_rescored": False, "test_metrics_source": "copied from models/model_metadata.json",
                           "matches_recorded_threshold_and_validation_metrics": True}
    else:
        print("warning: models/model_metadata.json not found; artifact has no recorded test metrics")
        meta["rebuild"] = {"rebuilt_on": meta["training_date"], "test_set_rescored": False, "test_metrics_source": None}
    assert not _TEST_SCORED
    ARTIFACT_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(art, ARTIFACT_PATH)
    print(f"rebuilt {ARTIFACT_PATH.name}; threshold {meta['operating_rule']['threshold']:.4f}; test split not scored")


def main(run_test: bool):
    (REPORTS / "figures").mkdir(parents=True, exist_ok=True)
    R, model = select(write_outputs=run_test)
    if not run_test:
        rebuild(R, model)
        return
    art = build_artifact(R, model)          # LOCK: model, calibration and threshold are fixed here
    R["test"] = evaluate_test(art)
    art["metadata"]["evaluation_summary"]["test"] = {**R["test"]["metrics"], "at_operating_rule": R["test"]["at_rule"]}
    ARTIFACT_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(art, ARTIFACT_PATH)
    (ARTIFACT_PATH.parent / "model_metadata.json").write_text(json.dumps(art["metadata"], indent=2))
    (REPORTS / "day3_metrics.json").write_text(json.dumps(R, indent=1, default=float))
    from src.report_day3 import write_reports
    write_reports(R, art["metadata"])
    print("full run done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-test", action="store_true", help="rebuild the model artifact without scoring the test set")
    main(not ap.parse_args().no_test)
