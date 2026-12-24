import numpy as np
import pytest

from src import evaluation as ev
from src.data import RAW_CSV, TARGET, load_raw
from src.scoring import ARTIFACT_PATH, load_artifact, score_frame
from src.splits import EXCLUDED, PRIMARY_RAW


def test_ranked_queue_counts_and_tie_break():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    p = np.array([0.9, 0.8, 0.8, 0.5, 0.4, 0.3, 0.2, 0.1, 0.1, 0.0])
    q = ev.ranked_queue(y, p, np.arange(10), 0.20)
    assert q["n_contacted"] == 2 and q["churners_captured"] == 1      # tie at 0.8 -> lower row id
    assert q["n_at_or_above_score"] == 3 and q["false_positives"] == 1 and q["churners_missed"] == 2
    assert q["lift"] == pytest.approx(0.5 / 0.3)


def test_threshold_and_reliability_helpers():
    y, p = np.array([1, 1, 0, 0]), np.array([0.9, 0.2, 0.6, 0.1])
    m = ev.threshold_metrics(y, p, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1) and m["f1"] == pytest.approx(0.5)
    assert ev.reliability_table(y, p)["count"].sum() == 4


@pytest.mark.skipif(not (ARTIFACT_PATH.exists() and RAW_CSV.exists()), reason="model file missing: run python src/train_day3.py --no-test")
def test_artifact_features_and_extra_columns_ignored():
    art = load_artifact()
    assert art["metadata"]["features"] == PRIMARY_RAW
    assert not set(art["metadata"]["features"]) & set(EXCLUDED)
    df = load_raw().head(50)
    full = score_frame(art, df)                                   # includes Status, Customer Value, Age, target
    only = score_frame(art, df.drop(columns=EXCLUDED + [TARGET]))
    assert np.array_equal(full.to_numpy(), only.to_numpy())
    assert full["churn_score"].between(0, 1).all()
