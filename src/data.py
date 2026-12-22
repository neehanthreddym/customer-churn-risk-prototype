"""Loading helpers. Raw file is never modified; cleaning happens in memory only."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "iranian_churn_raw.csv"
TARGET = "Churn"


def load_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    """Read the raw CSV; collapse the doubled spaces in a few raw column names."""
    df = pd.read_csv(path)
    df.columns = [" ".join(c.split()) for c in df.columns]
    return df
