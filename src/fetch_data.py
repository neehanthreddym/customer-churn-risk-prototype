"""Fetch UCI 'Iranian Churn' (id=563) and save it UNTOUCHED under data/raw/.

Source: UCI Machine Learning Repository, CC BY 4.0, DOI 10.24432/C5JW3Z.
"""
import json
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    ds = fetch_ucirepo(id=563)
    # No transformation: features and targets are concatenated column-wise only.
    df = pd.concat([ds.data.features, ds.data.targets], axis=1)
    df.to_csv(RAW / "iranian_churn_raw.csv", index=False)
    ds.variables.to_csv(RAW / "variables_metadata.csv", index=False)
    (RAW / "uci_metadata.json").write_text(json.dumps(ds.metadata, indent=2, default=str))
    print(f"saved {df.shape[0]} rows x {df.shape[1]} cols to {RAW}")
    print("feature cols:", list(ds.data.features.columns))
    print("target cols:", list(ds.data.targets.columns))


if __name__ == "__main__":
    main()
