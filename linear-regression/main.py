"""Estimate cloud bills and evaluate grouped out-of-fold predictions."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from linear_model import LinearRegression, regression_metrics
from cloud_data import (
    FEATURES, TARGET, CloudPreprocessor, prepare_labeled,
    cap_training_targets, profile_groups,
)


ROOT = Path(__file__).resolve().parent


def fit_pipeline(train):
    prep = CloudPreprocessor().fit(train)
    capped, limits = cap_training_targets(train[TARGET])
    model = LinearRegression().fit(prep.transform(train), capped)
    return prep, model, limits


def plot_results(actual, prediction, path):
    residual = actual - prediction
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    bounds = [min(actual.min(), prediction.min()), max(actual.max(), prediction.max())]
    ax.plot(bounds, bounds, "--", color="#94a3b8", label="Perfect prediction")
    ax.scatter(actual, prediction, color="#2563eb", s=38, alpha=0.8)
    ax.set(xlabel="Actual bill (USD)", ylabel="Predicted bill (USD)",
           title="Actual vs. out-of-fold prediction")
    ax.legend(frameon=False)
    ax = axes[1]
    ax.axhline(0, linestyle="--", color="#94a3b8")
    ax.scatter(prediction, residual, color="#0f766e", s=38, alpha=0.8)
    ax.set(xlabel="Predicted bill (USD)", ylabel="Actual − predicted (USD)",
           title="Out-of-fold residuals")
    for ax in axes:
        ax.grid(alpha=0.18)
    fig.suptitle("Grouped cross-validation | original, uncapped evaluation targets", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    df, audit = prepare_labeled(pd.read_csv(ROOT / "data/cloud_bills_raw.csv"))
    y = df[TARGET].to_numpy()
    groups = profile_groups(df)
    prediction = np.empty(len(df))
    baseline = np.empty(len(df))
    fold_ids = np.empty(len(df), dtype=int)
    # Equal input profiles never appear on opposite sides of a fold.
    for fold, held_out in enumerate(groups, 1):
        train = df.drop(index=held_out)
        prep, model, _ = fit_pipeline(train)
        prediction[held_out] = model.predict(prep.transform(df.iloc[held_out]))
        baseline[held_out] = train[TARGET].mean()
        fold_ids[held_out] = fold

    pd.DataFrame({"row_id": df.index + 1, "fold": fold_ids, "actual_usd": y,
                  "predicted_usd": prediction, "baseline_usd": baseline,
                  "residual_usd": y - prediction}).to_csv(
                      output / "oof_predictions.csv", index=False, float_format="%.6f")

    prep, model, limits = fit_pipeline(df)
    new = pd.read_csv(ROOT / "data/new_cloud_bills.csv")
    new.assign(predicted_bill_usd=model.predict(prep.transform(new))).to_csv(
        output / "new_bill_predictions.csv", index=False, float_format="%.2f")
    pd.DataFrame({"term": ["intercept"] + FEATURES, "weight": model.weights_}).to_csv(
        output / "coefficients.csv", index=False, float_format="%.8f")

    metrics = {
        **audit, "profile_groups": len(groups),
        "grouped_oof": regression_metrics(y, prediction),
        "grouped_mean_baseline": regression_metrics(y, baseline),
        "final_training_on_original_targets": regression_metrics(y, model.predict(prep.transform(df))),
        "final_training_target_cap_usd": limits,
        "final_imputation": prep.fill_,
        "final_design_rank": int(model.rank_),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    plot_results(y, prediction, output / "prediction_diagnostics.png")
    print(json.dumps(metrics, indent=2))
    print("\nNew predictions (actual bills are not available):")
    print(pd.read_csv(output / "new_bill_predictions.csv").to_string(index=False))


if __name__ == "__main__":
    main()
