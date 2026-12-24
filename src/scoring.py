"""Load the saved model artifact and score records.

The artifact is a joblib pickle: only load files you trust. It references classes in
`src.features`, so the repository root must be importable, and scikit-learn must match the
version recorded in the metadata.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from src.splits import PRIMARY_RAW

ARTIFACT_PATH = Path(__file__).resolve().parents[1] / "models" / "churn_model.joblib"


def load_artifact(path: Path = ARTIFACT_PATH) -> dict:
    art = joblib.load(path)
    assert art["metadata"]["features"] == PRIMARY_RAW, "artifact feature list does not match the code"
    return art


def score_frame(art: dict, frame: pd.DataFrame) -> pd.DataFrame:
    """`frame` uses the raw dataset column names (single-spaced, as from load_raw). Only the
    primary features are read; anything else (Status, Customer Value, Age) is ignored."""
    meta = art["metadata"]
    score = art["model"].predict_proba(frame[meta["features"]])[:, 1]
    return pd.DataFrame({"churn_score": score,
                         "predicted_label": (score >= meta["operating_rule"]["threshold"]).astype(int)},
                        index=frame.index)
