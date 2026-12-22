import hashlib

import pytest

from src.data import RAW_CSV, TARGET, load_raw

pytestmark = pytest.mark.skipif(not RAW_CSV.exists(), reason="run python src/fetch_data.py first")


def test_shape_and_columns():
    df = load_raw()
    assert df.shape == (3150, 14)
    assert TARGET in df.columns
    assert all("  " not in c for c in df.columns)


def test_no_missing_and_binary_target():
    df = load_raw()
    assert df.isna().sum().sum() == 0
    assert set(df[TARGET].unique()) == {0, 1}


def test_churn_rate():
    assert load_raw()[TARGET].sum() == 495


def test_raw_file_keeps_original_headers():
    assert "Call  Failure" in RAW_CSV.read_text().splitlines()[0]  # raw untouched
