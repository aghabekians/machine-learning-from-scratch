"""Deterministic validation and training-only imputation."""

import numpy as np
import pandas as pd


FEATURES = ["vcpu_hours", "tier", "load", "traffic_100gb"]
TARGET = "monthly_bill_usd"


def parse(raw):
    df = raw[FEATURES].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    for col in ["vcpu_hours", "traffic_100gb"]:
        df[col] = df[col].where(df[col] >= 0)
    df["tier"] = df["tier"].where(df["tier"].isin([1, 2, 3]))
    df["load"] = df["load"].where(df["load"].isin([1, 2, 3, 4, 5]))
    return df


def prepare_labeled(raw):
    df = parse(raw)
    df[TARGET] = pd.to_numeric(raw[TARGET], errors="coerce")
    df = df.drop_duplicates()
    removed_duplicates = len(raw) - len(df)
    before = len(df)
    # A negative bill is an invalid label here, not evidence of its absolute value.
    df = df[np.isfinite(df[TARGET]) & (df[TARGET] >= 0)].reset_index(drop=True)
    return df, {"raw_rows": len(raw), "duplicates_removed": removed_duplicates,
                "invalid_targets_removed": before - len(df), "eligible_rows": len(df)}


class CloudPreprocessor:
    def fit(self, raw):
        df = parse(raw)
        self.fill_ = {}
        for col in ["vcpu_hours", "traffic_100gb"]:
            self.fill_[col] = float(df[col].median())
        for col in ["tier", "load"]:
            modes = df[col].mode()
            if modes.empty:
                raise ValueError(f"No valid training values for {col}.")
            self.fill_[col] = float(modes.iloc[0])
        if not np.isfinite(list(self.fill_.values())).all():
            raise ValueError("Missing numeric training statistics.")
        return self

    def transform(self, raw):
        if not hasattr(self, "fill_"):
            raise RuntimeError("Fit the preprocessor first.")
        return parse(raw).fillna(self.fill_)


def cap_training_targets(y):
    """Retain the lab's IQR capping policy, but only for fitting targets."""
    y = np.asarray(y, dtype=float)
    q1, q3 = np.quantile(y, [0.25, 0.75])
    iqr = q3 - q1
    lo, hi = max(0.0, q1 - 1.5 * iqr), q3 + 1.5 * iqr
    return np.clip(y, lo, hi), (float(lo), float(hi))


def profile_groups(df):
    """Group equal validated feature tuples (including matching missing values)."""
    groups = {}
    for i, row in enumerate(df[FEATURES].itertuples(index=False, name=None)):
        key = tuple(None if pd.isna(v) else v for v in row)
        groups.setdefault(key, []).append(i)
    return list(groups.values())
