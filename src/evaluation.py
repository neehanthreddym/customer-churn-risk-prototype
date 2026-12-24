"""Metric, ranked-queue, threshold, reliability and segment helpers (pure functions)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

CAPACITY_PCTS = [0.05, 0.10, 0.20]
THRESHOLDS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
RELIABILITY_EDGES = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]


def probability_metrics(y, p) -> dict:
    return {"pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
            "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "n_exact_0_or_1": int(((p <= 0) | (p >= 1)).sum())}


def threshold_metrics(y, p, threshold: float) -> dict:
    y = np.asarray(y)
    pred = np.asarray(p) >= threshold
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"threshold": float(threshold), "alerts": tp + fp, "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def ranked_queue(y, p, row_ids, pct: float) -> dict:
    """Top ceil(pct*n) by score; ties broken by ascending row id (deterministic)."""
    y, p, row_ids = np.asarray(y), np.asarray(p), np.asarray(row_ids)
    n = math.ceil(round(pct * len(y), 9))
    order = np.lexsort((row_ids, -p))
    top = order[:n]
    captured = int(y[top].sum()); total = int(y.sum())
    cutoff = float(p[order[n - 1]])
    return {"capacity": f"top {int(pct * 100)}%", "n_contacted": n, "precision_at_n": captured / n,
            "recall_at_n": captured / total, "lift": (captured / n) / (total / len(y)),
            "churners_captured": captured, "churners_missed": total - captured, "false_positives": n - captured,
            "score_at_nth": cutoff, "n_at_or_above_score": int((p >= cutoff).sum())}


def reliability_table(y, p, edges=RELIABILITY_EDGES) -> pd.DataFrame:
    y, p = np.asarray(y), np.asarray(p)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        rows.append({"bin": f"{edges[b]:.1f}-{edges[b+1]:.1f}", "count": int(m.sum()),
                     "mean_score": float(p[m].mean()) if m.any() else float("nan"),
                     "observed_rate": float(y[m].mean()) if m.any() else float("nan")})
    return pd.DataFrame(rows)


def bootstrap_ci(y, p, fn, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            vals.append(fn(y[i], p[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def segment_errors(frame: pd.DataFrame, y, pred, segments: dict[str, pd.Series]) -> pd.DataFrame:
    y, pred = np.asarray(y), np.asarray(pred)
    rows = []
    for name, series in segments.items():
        vals = series.to_numpy()
        for v in sorted(pd.unique(vals), key=str):
            m = vals == v
            pos, neg = int((y[m] == 1).sum()), int((y[m] == 0).sum())
            fn = int((m & (y == 1) & (pred == 0)).sum()); fp = int((m & (y == 0) & (pred == 1)).sum())
            rows.append({"segment": name, "value": str(v), "n": int(m.sum()), "churners": pos, "fn": fn,
                         "miss_rate": fn / pos if pos else float("nan"), "non_churners": neg, "fp": fp,
                         "false_alarm_rate": fp / neg if neg else float("nan")})
    return pd.DataFrame(rows)
