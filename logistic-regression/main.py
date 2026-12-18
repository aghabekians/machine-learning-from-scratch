"""Predict binary passenger-flow overload using fixed training settings."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from logistic_model import LogisticRegression, classification_metrics
from passenger_data import (
    FEATURES, RAW_FEATURES, TARGET, PassengerPreprocessor,
    parse, prepare_labeled, stratified_split,
)


ROOT = Path(__file__).resolve().parent


def plot_results(model, test_metrics, path):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    ax.plot(model.loss_history_, color="#2563eb", linewidth=1.8)
    ax.set(xlabel="Gradient descent iteration", ylabel="Regularized log loss",
           title="Training objective")
    ax.grid(alpha=0.2)
    ax = axes[1]
    matrix = np.array([[test_metrics["tn"], test_metrics["fp"]],
                       [test_metrics["fn"], test_metrics["tp"]]])
    ax.imshow(matrix, cmap="Blues", vmin=0)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=21,
                    color="white" if matrix[i, j] > matrix.max() * 0.5 else "#172554")
    ax.set_xticks([0, 1], ["Normal", "Overload"])
    ax.set_yticks([0, 1], ["Normal", "Overload"])
    ax.set(xlabel="Predicted class", ylabel="Actual class", title="Held-out test confusion matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    raw = pd.read_csv(ROOT / "data/passenger_flow_raw.csv", dtype=object)
    df, audit = prepare_labeled(raw)
    train_idx, test_idx = stratified_split(df[TARGET], seed=42)
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    prep = PassengerPreprocessor().fit(train)
    X_train, X_test = prep.transform(train), prep.transform(test)
    model = LogisticRegression(lr=0.1, n_iter=3000, l2=1.0).fit(X_train, train[TARGET])

    # Threshold 0.5 and model settings are fixed in advance, not tuned on test.
    threshold = 0.5
    train_scores, test_scores = model.predict_proba(X_train), model.predict_proba(X_test)
    train_metrics = classification_metrics(train[TARGET], train_scores, threshold)
    test_metrics = classification_metrics(test[TARGET], test_scores, threshold)
    baseline_class = int(train[TARGET].mean() >= 0.5)
    baseline = classification_metrics(test[TARGET], np.full(len(test), baseline_class), threshold)
    pd.DataFrame({"row_id": test_idx + 1, "actual": test[TARGET].to_numpy(),
                  "p_overload": test_scores, "prediction": (test_scores >= threshold).astype(int)
                  }).to_csv(output / "test_predictions.csv", index=False, float_format="%.8f")
    split = pd.DataFrame({"row_id": df.index + 1, "split": "train", TARGET: df[TARGET]})
    split.loc[test_idx, "split"] = "test"
    split.to_csv(output / "split_manifest.csv", index=False)

    demo_raw = pd.read_csv(ROOT / "data/new_passenger_flow.csv", dtype=object)
    demo = parse(demo_raw)
    demo_y = pd.to_numeric(demo_raw[TARGET], errors="coerce").to_numpy()
    # Confirm exact validated profiles are not present in the development data.
    overlap = demo.merge(df[RAW_FEATURES].drop_duplicates(), on=RAW_FEATURES, how="inner")
    if len(overlap):
        raise ValueError("The demonstration data overlaps the development dataset.")
    demo_scores = model.predict_proba(prep.transform(demo))
    demo_raw.assign(p_overload=demo_scores,
                    prediction=(demo_scores >= threshold).astype(int)).to_csv(
                        output / "new_passenger_predictions.csv", index=False, float_format="%.8f")
    demo_metrics = classification_metrics(demo_y, demo_scores, threshold)

    pd.DataFrame({"iteration": np.arange(len(model.loss_history_)), "loss": model.loss_history_}
                 ).to_csv(output / "loss_history.csv", index=False, float_format="%.9f")
    pd.DataFrame({"feature": ["intercept"] + FEATURES,
                  "weight": np.r_[model.bias_, model.weights_]}).to_csv(
                      output / "weights.csv", index=False, float_format="%.8f")
    metrics = {
        **audit, "seed": 42, "train_rows": len(train), "test_rows": len(test),
        "demo_rows": len(demo), "threshold": threshold, "learning_rate": model.lr,
        "iterations": model.n_iter, "l2": model.l2,
        "initial_loss": model.loss_history_[0], "final_loss": model.loss_history_[-1],
        "train": train_metrics, "test": test_metrics, "test_majority_baseline": baseline,
        "additional_labeled_examples": demo_metrics,
        "imputation": prep.fill_, "scale_mean": prep.mean_.to_dict(), "scale_std": prep.std_.to_dict(),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    plot_results(model, test_metrics, output / "evaluation.png")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
