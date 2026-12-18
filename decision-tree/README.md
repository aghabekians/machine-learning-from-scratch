# Decision Tree — Watermelon Ripeness

A binary decision tree that classifies a watermelon as ripe (1) or not ripe (0) using four binary indicators of physical characteristics.

## Dataset and preprocessing

The [original CSV](./data/raw_watermelons.csv) has 20 synthetic examples with missing, invalid and duplicate values.

| Raw input | Treatment |
| --- | --- |
| Weight (kg) | Eligibility check: explicitly invalid weights outside (0, 30] are excluded; weight is not a model feature |
| Pitch (Hz) | Values outside 50–600 Hz are treated as missing |
| Spot color | Normalize text and accept yellow, orange, white or green |
| Stem | Normalize to dry or green |
| Gloss | Exclude explicitly invalid values outside 0–10 |
| Ripe | Binary target; exclude missing or invalid labels |

One duplicate, one missing target, and one row with invalid weight/gloss are removed, leaving **17 examples** (8 ripe, 9 not ripe). Within each training fold, numerical missing values are filled with the median and categorical missing values with the mode.

The four fixed rules are retained from the original lab:

| Binary feature | Indicates |
| --- | --- |
| `low_pitch` (x1) | Pitch ≤ 220 Hz |
| `yellow_or_orange_spot` (x2) | Spot is yellow or orange |
| `dry_stem` (x3) | Stem is dry |
| `low_gloss` (x4) | Gloss ≤ 4 |

## Algorithm

Gini impurity for a binary target is

$$
G = 1-p^2-(1-p)^2
$$

For each possible binary split, the tree minimizes weighted impurity:

$$
G_{split} = \frac{n_L}{n}G_L + \frac{n_R}{n}G_R
$$

The best split is selected recursively. Splitting stops at a pure node, a maximum depth of 4, when no unused features remain, or when no nonempty split reduces impurity. Leaves predict the majority class (ties are assigned class 0). The implementation supports binary features only and does not search continuous thresholds or perform pruning.

![Decision tree fitted on all 17 eligible examples](./results/tree.png)

## Evaluation

Leave-one-out cross-validation (LOOCV) is appropriate for this demonstration because the dataset is very small. Each row is held out once; imputation and tree fitting use the remaining rows only. No tuning is performed on the held-out labels. Repeated binary patterns can occur in different folds because they represent distinct raw examples.

| Metric | Result |
| --- | ---: |
| Eligible examples | 17 |
| Correct out-of-fold predictions | 14 |
| LOOCV accuracy | 82.35% |
| Fold-wise majority baseline | 52.94% |
| Final model training accuracy | 94.12% |

Out-of-fold confusion matrix (rows = actual, columns = predicted):

| | Not ripe | Ripe |
| --- | ---: | ---: |
| Not ripe | 8 | 1 |
| Ripe | 2 | 6 |

Unlike the original lab, which removed conflicting encoded patterns before the train/test split, this experiment keeps all eligible rows, including the one conflicting binary pattern in the final encoded table. Therefore errors that cannot be resolved using the four binary inputs are not hidden.

The final tree fitted on all eligible records predicts **ripe** for the binary example `[1, 1, 0, 0]`. This example has no independent ground-truth label.

## Run

From the repository root:

```bash
python decision-tree/main.py
```

The [metrics](./results/metrics.json), [out-of-fold predictions](./results/loo_predictions.csv), [final encoded data](./results/encoded_final_data.csv), and [text tree](./results/tree.txt) are included. The final encoded data is illustrative and is not used to estimate LOOCV preprocessing.

## Limitations

The data and rule thresholds are educational, not validated measures of agricultural ripeness. The sample size, repeated binary patterns and conflicting labels limit the evidence of generalization. Do not use this model for commercial quality control.
