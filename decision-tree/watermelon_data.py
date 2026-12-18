"""Validation and fold-fitted preprocessing for the watermelon lab."""

import numpy as np
import pandas as pd


RAW_FEATURES = ["weight_kg", "pitch_hz", "spot", "stem", "gloss"]
FEATURES = ["low_pitch", "yellow_or_orange_spot", "dry_stem", "low_gloss"]
TARGET = "ripe"


def parse(raw):
    df = raw[RAW_FEATURES].copy()
    for col in ["spot", "stem"]:
        df[col] = df[col].astype("string").str.strip().str.lower()
    df["spot"] = df["spot"].where(df["spot"].isin(["yellow", "orange", "white", "green"]))
    df["stem"] = df["stem"].where(df["stem"].isin(["dry", "green"]))
    for col in ["weight_kg", "pitch_hz", "gloss"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    df["pitch_hz"] = df["pitch_hz"].where(df["pitch_hz"].between(50, 600))
    return df


def prepare_labeled(raw):
    df = parse(raw)
    df[TARGET] = pd.to_numeric(raw[TARGET], errors="coerce")
    df = df.drop_duplicates()
    duplicates = len(raw) - len(df)
    before = len(df)
    df = df[df[TARGET].isin([0, 1])]
    invalid_target = before - len(df)
    before = len(df)
    # Preserve the lab's eligibility rule for explicitly invalid weight/gloss.
    valid_weight = df["weight_kg"].isna() | df["weight_kg"].between(0, 30, inclusive="right")
    valid_gloss = df["gloss"].isna() | df["gloss"].between(0, 10)
    df = df[valid_weight & valid_gloss].copy()
    audit = {"raw_rows": len(raw), "duplicates_removed": duplicates,
             "invalid_target_rows_removed": invalid_target,
             "invalid_weight_or_gloss_rows_removed": before - len(df),
             "eligible_rows": len(df)}
    df[TARGET] = df[TARGET].astype(int)
    return df.reset_index(drop=True), audit


class WatermelonPreprocessor:
    def fit(self, raw):
        df = parse(raw)
        df["gloss"] = df["gloss"].where(df["gloss"].between(0, 10))
        self.fill_ = {}
        # Weight is not one of the four model inputs.
        for col in ["pitch_hz", "gloss"]:
            self.fill_[col] = float(df[col].median())
        for col in ["spot", "stem"]:
            modes = df[col].mode()
            if modes.empty:
                raise ValueError(f"No valid values for {col}.")
            self.fill_[col] = str(modes.iloc[0])
        if not all(np.isfinite(self.fill_[c]) for c in ["pitch_hz", "gloss"]):
            raise ValueError("Numeric features have no valid training values.")
        return self

    def transform(self, raw):
        if not hasattr(self, "fill_"):
            raise RuntimeError("Fit the preprocessor first.")
        df = parse(raw)
        df["gloss"] = df["gloss"].where(df["gloss"].between(0, 10))
        df = df.fillna(self.fill_)
        return pd.DataFrame({
            FEATURES[0]: (df["pitch_hz"] <= 220).astype(int),
            FEATURES[1]: df["spot"].isin(["yellow", "orange"]).astype(int),
            FEATURES[2]: (df["stem"] == "dry").astype(int),
            FEATURES[3]: (df["gloss"] <= 4).astype(int),
        }, index=df.index)
