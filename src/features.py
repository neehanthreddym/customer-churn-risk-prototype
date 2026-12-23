"""Leakage-safe feature engineering and preprocessing.

Everything here is either STATELESS and row-wise (engineered features), or lives inside the
sklearn Pipeline so it is fit on the training data only (imputation, encoding, scaling).

Engineered features - why each is leakage-safe
  Each is a row-wise function of month 1-9 usage columns of the SAME customer. None uses the
  target, any cross-row statistic, `Status`, `Customer Value` or `Age`. Denominators are
  smoothed (+1) or guarded, so no NaN/inf is produced.
    avg_call_seconds         Seconds of Use / Frequency of use (0 when no calls)
    call_failure_rate        Call Failure / (Frequency of use + 1)
    sms_to_call_ratio        Frequency of SMS / (Frequency of use + 1)
    distinct_numbers_per_call Distinct Called Numbers / (Frequency of use + 1)
    no_voice_usage           1 if Seconds of Use == 0 (binary)
Caveat: they inherit the unverified assumption that all inputs stop at month 9 (UCI says so).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ENGINEERED_NUMERIC = ["avg_call_seconds", "call_failure_rate", "sms_to_call_ratio", "distinct_numbers_per_call"]
ENGINEERED_BINARY = ["no_voice_usage"]
SKEWED = ["Call Failure", "Seconds of Use", "Frequency of use", "Frequency of SMS", "Distinct Called Numbers"]
ORDINAL = ["Charge Amount", "Age Group"]            # ordered bands, kept as ordered integers
BINARY = ["Complains", "Tariff Plan"]               # categorical/binary (Tariff: 1=PAYG, 2=contract)
PLAIN_NUMERIC = ["Subscription Length"]


class AddEngineeredFeatures(BaseEstimator, TransformerMixin):
    """Stateless, row-wise. Returns the input frame plus engineered columns."""

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        calls = X["Frequency of use"].astype(float)
        sec = X["Seconds of Use"].astype(float)
        X["avg_call_seconds"] = np.where(calls > 0, sec / np.where(calls > 0, calls, 1.0), 0.0)
        X["call_failure_rate"] = X["Call Failure"] / (calls + 1.0)
        X["sms_to_call_ratio"] = X["Frequency of SMS"] / (calls + 1.0)
        X["distinct_numbers_per_call"] = X["Distinct Called Numbers"] / (calls + 1.0)
        X["no_voice_usage"] = (sec == 0).astype(int)
        return X

    def get_feature_names_out(self, input_features=None):  # pragma: no cover
        return np.array(list(input_features) + ENGINEERED_NUMERIC + ENGINEERED_BINARY)


def _log1p(x):
    return np.log1p(np.clip(x, 0, None))


def build_preprocessor(binary_cols: list[str], scale: bool) -> ColumnTransformer:
    """ColumnTransformer; imputers/encoders/scalers are fitted only when the enclosing
    Pipeline is fitted (i.e. on training data / training folds)."""
    def num_steps(log: bool, sc: bool):
        steps = [("impute", SimpleImputer(strategy="median"))]
        if log:
            steps.append(("log1p", FunctionTransformer(_log1p, feature_names_out="one-to-one")))
        if sc:
            steps.append(("scale", StandardScaler()))
        return Pipeline(steps)

    ord_steps = [("impute", SimpleImputer(strategy="most_frequent"))] + ([("scale", StandardScaler())] if scale else [])
    bin_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                         ("onehot", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False))])
    ct = ColumnTransformer([
        ("skewed", num_steps(True, scale), SKEWED + ENGINEERED_NUMERIC),
        ("tenure", num_steps(False, scale), PLAIN_NUMERIC),
        ("ordinal", Pipeline(ord_steps), ORDINAL),
        ("binary", bin_pipe, binary_cols + ENGINEERED_BINARY),
    ], verbose_feature_names_out=False)
    ct.set_output(transform="pandas")
    return ct


def build_pipeline(estimator, variant: str = "primary", scale: bool = False) -> Pipeline:
    """variant: 'primary' (no Status/Customer Value/Age) or 'sensitivity' (primary + Status)."""
    binary_cols = BINARY + (["Status"] if variant == "sensitivity" else [])
    return Pipeline([("engineer", AddEngineeredFeatures()),
                     ("prep", build_preprocessor(binary_cols, scale)),
                     ("model", estimator)])
