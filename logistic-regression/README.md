# Logistic Regression — Passenger-Flow Overload

A binary classifier that predicts whether passenger flow at a transit stop will exceed the operational capacity threshold, using time, weather and recent passenger counts. The labels in the dataset are synthetic and no numeric overload threshold is specified.

## Dataset

The [development dataset](./data/passenger_flow_raw.csv) contains 66 original lab records.

| Raw feature | Meaning |
| --- | --- |
| `hour` | Hour of day (0–23) |
| `weekday` | Day of week |
| `weather` | Weather category |
| `holiday` | Public holiday flag |
| `temp` | Temperature (°C) |
| `prev_hour` | Passenger count in the preceding hour |
| `prev_week` | Count for the corresponding slot the previous week |
| `overload` | Target: normal (0) or overload (1) |

Normalize text and invalid values; remove duplicate rows, missing or invalid targets and rows without a usable time/day. This leaves 63 observations (35 normal and 28 overloaded).

Split into 47 training and 16 held-out test rows using stratified sampling (seed 42). Only the training rows determine medians, modes and scaling parameters.

## Feature engineering

- Encode hour with sine and cosine to preserve its cyclic nature.
- Add rush-hour (7–9 and 17–19 inclusive) and weekend indicators.
- Encode holiday as binary and weather with rain, snow and other indicators (clear is the reference category).
- Standardize temperature and recent passenger counts with training means and standard deviations.

The final feature matrix has 11 columns.

## Algorithm

The model estimates the probability of the positive class using

$$
p = \sigma(Xw+b), \qquad \sigma(z)=\frac{1}{1+e^{-z}}.
$$

The loss adds L2 regularization to binary cross-entropy:

$$
J = -\frac{1}{m}\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)]
+\frac{\lambda}{2m}\|w\|_2^2.
$$

The code evaluates cross-entropy directly from logits for numerical stability, and records the entire objective after every parameter update. The bias is not regularized.

Full-batch gradient descent uses the updates

$$
\nabla_w J=\frac{X^T(p-y)+\lambda w}{m},
\qquad
\nabla_b J=\frac{\sum_i(p_i-y_i)}{m}.
$$

The original learning rate (0.1), iteration count (3000) and L2 parameter (1.0) are fixed. A score of 0.5 or higher is classified as overload. No threshold is selected from the test data.

## Results

| Metric | Training (47) | Held-out test (16) | Additional labeled examples (10) |
| --- | ---: | ---: | ---: |
| Accuracy | 93.62% | 100.00% | 100.00% |
| Precision | 0.909 | 1.000 | 1.000 |
| Recall | 0.952 | 1.000 | 1.000 |
| F1 score | 0.930 | 1.000 | 1.000 |
| ROC AUC | 0.995 | 1.000 | 1.000 |

The training-majority baseline achieves 56.25% accuracy and a ROC AUC of 0.5 on the held-out set. The model correctly classifies all 9 normal and all 7 overload test examples. Its training objective decreases from 0.693147 to 0.217972.

![Loss history and held-out test confusion matrix](./results/evaluation.png)

The [additional 10 examples](./data/new_passenger_flow.csv) come from the original exercise and were not included in any training or threshold selection. The script checks for exact overlapping validated profiles before evaluation.

## Run

```bash
python logistic-regression/main.py
```

See [metrics and preprocessing statistics](./results/metrics.json), [test predictions](./results/test_predictions.csv), [split indices](./results/split_manifest.csv), [full loss history](./results/loss_history.csv), [model weights](./results/weights.csv) and [additional predictions](./results/new_passenger_predictions.csv).

## Limitations

The perfect holdout accuracy is not evidence of perfect performance in deployment. Both evaluation sets are small, deliberately constructed educational examples. There are no stop IDs, timestamps or independently observed overload thresholds, so real-world temporal and geographic generalization cannot be assessed. Model scores are not independently calibrated. Weight magnitudes across different feature scales are not causal effects.

An operational model would require real, time-ordered data, a capacity definition, independent validation, and a threshold selected using the costs of missed overloads and false alerts.
