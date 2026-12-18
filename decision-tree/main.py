"""Evaluate the decision tree on the original watermelon dataset."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from watermelon_data import FEATURES, TARGET, WatermelonPreprocessor, prepare_labeled
from tree import DecisionTree


ROOT = Path(__file__).resolve().parent


def draw_tree(model, path):
    fig, ax = plt.subplots(figsize=(11, 6))
    leaves = []
    positions = {}

    def layout(node, depth):
        if node.feature is None:
            x = len(leaves)
            leaves.append(node)
        else:
            x = (layout(node.left, depth + 1) + layout(node.right, depth + 1)) / 2
        positions[id(node)] = (x, -depth)
        return x

    layout(model.root_, 0)
    labels = ["Pitch ≤ 220 Hz", "Yellow/orange spot", "Dry stem", "Gloss ≤ 4"]

    def draw(node):
        x, y = positions[id(node)]
        leaf = node.feature is None
        label = ("Ripe" if node.label else "Not ripe") if leaf else labels[node.feature]
        if not leaf:
            for child, branch in [(node.left, "No (0)"), (node.right, "Yes (1)")]:
                cx, cy = positions[id(child)]
                ax.plot([x, cx], [y, cy], color="#64748b", zorder=1)
                ax.text((x + cx) / 2, (y + cy) / 2, branch, fontsize=9,
                        ha="center", bbox=dict(facecolor="white", edgecolor="none", pad=1))
                draw(child)
        color = "#dbeafe" if not leaf else ("#dcfce7" if node.label else "#fee2e2")
        ax.text(x, y, f"{label}\nn={node.samples} | Gini={node.impurity:.2f}",
                ha="center", va="center", fontsize=10, zorder=3,
                bbox=dict(boxstyle="round,pad=0.6", facecolor=color, edgecolor="#94a3b8"))
    draw(model.root_)
    ax.set_xlim(-0.7, max(0.7, len(leaves) - 0.3))
    ax.set_ylim(min(y for _, y in positions.values()) - 0.5, 0.55)
    ax.axis("off")
    ax.set_title("Final tree fitted on all eligible examples", fontsize=15, pad=12)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    raw = pd.read_csv(ROOT / "data/raw_watermelons.csv")
    df, audit = prepare_labeled(raw)
    y = df[TARGET].to_numpy()
    predictions, baseline = np.zeros(len(df), dtype=int), np.zeros(len(df), dtype=int)
    # Leave-one-out: every row is held out once, including ambiguous patterns.
    for i in range(len(df)):
        train = df.drop(index=i)
        test = df.iloc[[i]]
        prep = WatermelonPreprocessor().fit(train)
        model = DecisionTree(max_depth=4).fit(prep.transform(train), train[TARGET])
        predictions[i] = model.predict(prep.transform(test))[0]
        baseline[i] = int(train[TARGET].mean() > 0.5)

    final_prep = WatermelonPreprocessor().fit(df)
    X = final_prep.transform(df)
    final_model = DecisionTree(max_depth=4).fit(X, y)
    encoded = X.assign(ripe=y)
    conflicting_patterns = int((encoded.groupby(FEATURES)[TARGET].nunique() > 1).sum())
    table = pd.DataFrame({"row_id": df.index + 1, "actual": y,
                          "loo_prediction": predictions, "majority_baseline": baseline})
    table.to_csv(output / "loo_predictions.csv", index=False)
    encoded.to_csv(output / "encoded_final_data.csv", index=False)
    example = np.array([[1, 1, 0, 0]])
    metrics = {
        **audit, "positives": int(y.sum()), "conflicting_encoded_patterns": conflicting_patterns,
        "loo_accuracy": float(np.mean(predictions == y)),
        "loo_majority_accuracy": float(np.mean(baseline == y)),
        "loo_correct": int((predictions == y).sum()),
        "loo_confusion_matrix": [[int(((y == a) & (predictions == p)).sum()) for p in (0, 1)]
                                 for a in (0, 1)],
        "final_training_accuracy": float(np.mean(final_model.predict(X) == y)),
        "example_binary_features": example[0].tolist(),
        "example_prediction": int(final_model.predict(example)[0]),
        "final_imputation": final_prep.fill_,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (output / "tree.txt").write_text(final_model.describe(FEATURES) + "\n")
    draw_tree(final_model, output / "tree.png")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
