"""Deduplication, feature-vector groups, and the reproducible train/val/test split.

Rules (from the Day 1 audit):
  * exact duplicate rows (all 14 columns incl. target) are removed BEFORE splitting;
  * rows with identical feature vectors (even if labels conflict) are kept, but every
    such group is assigned to exactly ONE split / CV fold (group-aware);
  * no time-based split is possible (no timestamps).
The group key uses the PRIMARY model features. That key is coarser than the full
13-feature vector, so it also keeps the sensitivity variant (primary + Status) leak-free
across splits. Engineered features are functions of the primary features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data import TARGET

SEED = 42
# Excluded from the primary model (Day 1 leakage / redundancy decisions).
EXCLUDED = ["Status", "Customer Value", "Age"]
PRIMARY_RAW = ["Call Failure", "Complains", "Subscription Length", "Charge Amount", "Seconds of Use",
               "Frequency of use", "Frequency of SMS", "Distinct Called Numbers", "Age Group", "Tariff Plan"]
SENSITIVITY_RAW = PRIMARY_RAW + ["Status"]
ALL_FEATURES = [c for c in PRIMARY_RAW + EXCLUDED]


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows (features + target); keep the first, preserve raw row ids."""
    out = df.drop_duplicates(keep="first").copy()
    out.index.name = "raw_row_id"
    return out


def add_group_ids(df: pd.DataFrame, cols: list[str] = PRIMARY_RAW) -> pd.Series:
    """Integer group id per identical feature vector over `cols`."""
    return df.groupby(cols, sort=False).ngroup().rename("group_id")


def group_summary(df: pd.DataFrame, cols: list[str]) -> dict:
    g = df.groupby(cols, sort=False)[TARGET]
    size, nun = g.size(), g.nunique()
    return {"n_groups": int(len(size)), "groups_with_multiple_rows": int((size > 1).sum()),
            "rows_in_multi_row_groups": int(size[size > 1].sum()),
            "groups_with_conflicting_labels": int((nun > 1).sum())}


def make_split(df: pd.DataFrame, groups: pd.Series, seed: int = SEED) -> pd.Series:
    """Return a Series of 'train'/'val'/'test' (index = df.index), ~60/20/20, stratified by
    label and grouped by feature vector. Deterministic given `seed`.
    Stage 1: 5-fold StratifiedGroupKFold, one fold -> test (~20%).
    Stage 2: 4-fold StratifiedGroupKFold on the rest, one fold -> val (~20% of total)."""
    y = df[TARGET].to_numpy()
    g = groups.to_numpy()
    idx = np.arange(len(df))
    sgk5 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    rest, test = next(sgk5.split(idx, y, g))
    sgk4 = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    tr, va = next(sgk4.split(rest, y[rest], g[rest]))
    label = np.empty(len(df), dtype=object)
    label[rest[tr]] = "train"; label[rest[va]] = "val"; label[test] = "test"
    return pd.Series(label, index=df.index, name="split")


def describe_split(df: pd.DataFrame, split: pd.Series, groups: pd.Series) -> pd.DataFrame:
    rows = []
    for s in ["train", "val", "test"]:
        m = split == s
        rows.append({"split": s, "rows": int(m.sum()), "churners": int(df.loc[m, TARGET].sum()),
                     "churn_rate": float(df.loc[m, TARGET].mean()), "groups": int(groups[m].nunique())})
    return pd.DataFrame(rows).set_index("split")
