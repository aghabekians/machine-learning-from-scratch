"""Passenger-flow validation, feature engineering and train-fitted scaling."""

import numpy as np
import pandas as pd


RAW_FEATURES = ["hour", "weekday", "weather", "holiday", "temp", "prev_hour", "prev_week"]
TARGET = "overload"
FEATURES = ["hour_sin", "hour_cos", "is_rush", "is_weekend", "holiday",
            "w_rain", "w_snow", "w_other", "temp", "prev_hour", "prev_week"]
SCALE = ["temp", "prev_hour", "prev_week"]
DAYS = {
    "mon": 0, "monday": 0, "tue": 1, "tues": 1, "tuesday": 1,
    "wed": 2, "wednesday": 2, "thu": 3, "thur": 3, "thurs": 3, "thursday": 3,
    "fri": 4, "friday": 4, "sat": 5, "saturday": 5, "sun": 6, "sunday": 6,
}
HOLIDAYS = {"yes": 1, "y": 1, "true": 1, "1": 1, "1.0": 1,
            "no": 0, "n": 0, "false": 0, "0": 0, "0.0": 0}
WEATHER = {"clear": "clear", "sunny": "clear", "rain": "rain", "rainy": "rain",
           "snow": "snow", "snowy": "snow"}
LIMITS = {"hour": (0, 23), "temp": (-30, 45), "prev_hour": (0, 300), "prev_week": (0, 300)}


def parse(raw):
    df = raw[RAW_FEATURES].copy()
    for col in ["weekday", "weather", "holiday"]:
        df[col] = df[col].astype("string").str.strip().str.lower()
    df["weekday"] = df["weekday"].map(DAYS)
    df["holiday"] = df["holiday"].map(HOLIDAYS)
    weather = df["weather"]
    df["weather"] = weather.map(WEATHER).fillna("other").where(weather.notna())
    for col, (lo, hi) in LIMITS.items():
        values = pd.to_numeric(df[col], errors="coerce")
        df[col] = values.where(values.between(lo, hi))
    df["hour"] = df["hour"].where(df["hour"].mod(1) == 0)
    return df


def prepare_labeled(raw):
    df = parse(raw)
    df[TARGET] = pd.to_numeric(raw[TARGET], errors="coerce")
    df = df.drop_duplicates()
    audit = {"raw_rows": len(raw), "duplicates_removed": len(raw) - len(df)}
    before = len(df)
    df = df[df[TARGET].isin([0, 1])]
    audit["invalid_targets_removed"] = before - len(df)
    before = len(df)
    df = df.dropna(subset=["hour", "weekday"]).copy()
    audit["invalid_time_rows_removed"] = before - len(df)
    audit["eligible_rows"] = len(df)
    df[TARGET] = df[TARGET].astype(int)
    if df.duplicated(subset=RAW_FEATURES).any():
        raise ValueError("Conflicting labels for identical validated profiles.")
    return df.reset_index(drop=True), audit


def build_features(df):
    f = pd.DataFrame(index=df.index)
    angle = 2 * np.pi * df["hour"] / 24
    f["hour_sin"], f["hour_cos"] = np.sin(angle), np.cos(angle)
    f["is_rush"] = (df["hour"].between(7, 9) | df["hour"].between(17, 19)).astype(int)
    f["is_weekend"] = (df["weekday"] >= 5).astype(int)
    f["holiday"] = df["holiday"].astype(int)
    for cat in ["rain", "snow", "other"]:
        f[f"w_{cat}"] = (df["weather"] == cat).astype(int)
    f[SCALE] = df[SCALE]
    return f[FEATURES]


class PassengerPreprocessor:
    def fit(self, raw):
        # Input to this pipeline is already parsed by parse()/prepare_labeled().
        df = raw[RAW_FEATURES]
        self.fill_ = {col: float(df[col].median()) for col in SCALE}
        for col in ["hour", "weekday", "holiday", "weather"]:
            values = df[col].mode()
            if values.empty:
                raise ValueError(f"No valid training values for {col}.")
            self.fill_[col] = str(values.iloc[0]) if col == "weather" else int(values.iloc[0])
        if not np.isfinite([self.fill_[col] for col in SCALE]).all():
            raise ValueError("Missing numeric training statistics.")
        features = build_features(df.fillna(self.fill_))
        self.mean_ = features[SCALE].mean()
        std = features[SCALE].std(ddof=0)
        self.std_ = std.where(std > 0, 1.0)
        return self

    def transform(self, parsed):
        if not hasattr(self, "fill_"):
            raise RuntimeError("Fit the preprocessor first.")
        features = build_features(parsed[RAW_FEATURES].fillna(self.fill_))
        features[SCALE] = (features[SCALE] - self.mean_) / self.std_
        return features


def stratified_split(y, test_size=0.25, seed=42):
    y = np.asarray(y)
    if y.ndim != 1 or not np.array_equal(np.unique(y), [0, 1]) or not 0 < test_size < 1:
        raise ValueError("Both classes and a valid holdout fraction are required.")
    rng = np.random.RandomState(seed)
    held_out = []
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test_size))
        if n_test < 1 or n_test >= len(idx):
            raise ValueError("Insufficient rows for a stratified split.")
        held_out.extend(idx[:n_test])
    test = np.array(sorted(held_out))
    train = np.setdiff1d(np.arange(len(y)), test)
    return train, test
