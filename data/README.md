# data/

`raw/` holds the **untouched** download of UCI "Iranian Churn" (dataset 563).

| File | Content |
|---|---|
| `raw/iranian_churn_raw.csv` | 3,150 rows × 14 cols: `fetch_ucirepo(id=563)` features + target concatenated column-wise, original column names (some contain doubled spaces), no other change |
| `raw/variables_metadata.csv` | `ds.variables` as returned by ucimlrepo |
| `raw/uci_metadata.json` | `ds.metadata` as returned by ucimlrepo (includes UCI's variable descriptions) |

Source: https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset · DOI 10.24432/C5JW3Z · CC BY 4.0 (per the UCI dataset page; the ucimlrepo metadata `license` field was empty).
Regenerate with `python src/fetch_data.py` (overwrites `raw/`). Never edit these files by hand; clean in memory (`src/data.py`) or write to a new folder.

`processed/split_assignments.csv` (derived, Day 2): one row per deduplicated customer record with `raw_row_id` (row number in `raw/iranian_churn_raw.csv`), `group_id` (identical primary-feature vector) and `split` (train/val/test, seed 42). Regenerate with `python src/train_baselines.py`. The test split was assigned in Day 2 and scored at the end of Day 3, after the model and threshold were locked.
