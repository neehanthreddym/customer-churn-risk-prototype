import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from src.data import RAW_CSV, TARGET, load_raw
from src.features import ENGINEERED_BINARY, ENGINEERED_NUMERIC, AddEngineeredFeatures, build_pipeline
from src.splits import EXCLUDED, PRIMARY_RAW, SEED, add_group_ids, deduplicate, make_split

pytestmark = pytest.mark.skipif(not RAW_CSV.exists(), reason="run python src/fetch_data.py first")


@pytest.fixture(scope="module")
def data():
    dd = deduplicate(load_raw())
    g = add_group_ids(dd, PRIMARY_RAW)
    return dd, g, make_split(dd, g, SEED)


def test_dedup_counts(data):
    dd, _, _ = data
    assert len(dd) == 2850 and int(dd[TARGET].sum()) == 446
    assert not dd.duplicated().any()


def test_primary_features_exclude_leakage_fields():
    assert not set(EXCLUDED) & set(PRIMARY_RAW)
    assert len(PRIMARY_RAW) == 10


def test_split_covers_all_rows_and_is_group_disjoint(data):
    dd, g, sp = data
    assert set(sp.unique()) == {"train", "val", "test"} and len(sp) == len(dd)
    sets = {k: set(g[sp == k]) for k in ["train", "val", "test"]}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"])
    # identical primary feature vectors never straddle splits
    key = dd[PRIMARY_RAW].astype(str).agg("|".join, axis=1)
    assert (pd.DataFrame({"k": key, "s": sp}).groupby("k")["s"].nunique() == 1).all()


def test_split_is_stratified_and_reproducible(data):
    dd, g, sp = data
    rates = dd.groupby(sp)[TARGET].mean()
    assert (rates - dd[TARGET].mean()).abs().max() < 0.01
    assert make_split(dd, g, SEED).equals(sp)
    fractions = sp.value_counts(normalize=True)
    assert abs(fractions["train"] - 0.6) < 0.02 and abs(fractions["test"] - 0.2) < 0.02


def test_engineered_features_finite_and_no_target_or_excluded_use(data):
    dd, _, _ = data
    out = AddEngineeredFeatures().transform(dd[PRIMARY_RAW])
    new = out[ENGINEERED_NUMERIC + ENGINEERED_BINARY]
    assert np.isfinite(new.to_numpy()).all()
    assert not set(out.columns) & (set(EXCLUDED) | {TARGET})


def test_scaler_fitted_on_train_only(data):
    dd, _, sp = data
    tr = dd[sp == "train"]
    pipe = build_pipeline(LogisticRegression(max_iter=500), "primary", scale=True).fit(tr[PRIMARY_RAW], tr[TARGET])
    scaler = pipe.named_steps["prep"].named_transformers_["tenure"].named_steps["scale"]
    assert scaler.mean_[0] == pytest.approx(tr["Subscription Length"].mean())
    assert scaler.mean_[0] != pytest.approx(dd["Subscription Length"].mean(), abs=1e-9)


def test_pipeline_variants_columns(data):
    dd, _, sp = data
    tr = dd[sp == "train"]
    prim = build_pipeline(LogisticRegression(max_iter=500), "primary", True).fit(tr[PRIMARY_RAW], tr[TARGET])
    names = list(prim.named_steps["prep"].get_feature_names_out())
    assert not any(n in names for n in ["Status", "Customer Value", "Age"])
    sens = build_pipeline(LogisticRegression(max_iter=500), "sensitivity", True).fit(tr[PRIMARY_RAW + ["Status"]], tr[TARGET])
    assert any("Status" in n for n in sens.named_steps["prep"].get_feature_names_out())


def test_experiment_table_never_scores_test():
    from src.train_baselines import EXPERIMENTS_CSV
    if not EXPERIMENTS_CSV.exists():
        pytest.skip("run python src/train_baselines.py first")
    exp = pd.read_csv(EXPERIMENTS_CSV)
    assert set(exp["eval_scope"]) == {"cv_train_mean", "validation"}
    assert (exp["seed"] == 42).all()
