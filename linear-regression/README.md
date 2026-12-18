# Linear Regression — Cloud Bill Prediction

A multiple linear regression model that estimates a monthly cloud infrastructure bill in US dollars from four input variables.

## Dataset

The [raw dataset](./data/cloud_bills_raw.csv) is exported from the original lab's 28 records. Column names are descriptive replacements for X1–X4 and y.

| Feature | Description |
| --- | --- |
| `vcpu_hours` | vCPU operating hours |
| `tier` | 1 Basic, 2 Standard, 3 Premium |
| `load` | Workload level from 1 to 5 |
| `traffic_100gb` | Outbound traffic in hundreds of GB |
| `monthly_bill_usd` | Target: monthly bill (USD) |

One duplicate and one invalid negative target are removed, leaving **26 records**. Negative resource values and invalid tier/load values are treated as missing rather than assumed to be their absolute values. Continuous features use median imputation; tier and load use mode imputation.

The original lab's IQR capping policy is retained for training targets:

$$
[Q_1-1.5\,IQR,\ Q_3+1.5\,IQR]
$$

The lower bound is restricted to zero. The bounds and imputation statistics are calculated separately on each training fold. Evaluation targets are never capped. Capping may reduce the influence of unusual labels but also suppress genuine high bills; it is an explicitly stated educational modeling choice.

## Algorithm

The model predicts

$$
\hat y = w_0 + w_1x_1 + w_2x_2 + w_3x_3 + w_4x_4
$$

and minimizes the sum of squared residuals using an augmented design matrix with an intercept column.

The normal equation is

$$
(X^TX)w = X^Ty.
$$

Instead of explicitly forming the inverse of the Gram matrix, the implementation calls NumPy's `linalg.lstsq` on the design matrix. This solves the same ordinary least-squares objective and also handles rank-deficient inputs.

## Evaluation

The original report evaluated the fitted model using the same cleaned records and treated four unlabeled examples as a test set. Its reported R² of 0.9967 did not reproduce with the supplied script (which computed approximately 0.8929 on its modified training targets). Neither number is an independent estimate of generalization.

The updated project uses **grouped leave-one-out cross-validation**. All observations with an identical validated raw feature tuple are held out together. This matters because the same profile appears with bills of $498 and $1,200. Both values remain in the evaluation.

There are 25 feature-profile groups among 26 valid observations. In each fold, imputation and the target capping bounds come only from the fitting rows. The baseline predicts the mean of the original fitting targets. Regression metrics are calculated across all 26 out-of-fold predictions against the original labels.

| Metric | Mean baseline | Linear regression |
| --- | ---: | ---: |
| MAE (USD) | 107.43 | 36.98 |
| MSE (USD²) | 39,602.68 | 18,815.88 |
| RMSE (USD) | 199.00 | 137.17 |
| R² | -0.108 | 0.473 |

![Grouped out-of-fold predictions and residuals](./results/prediction_diagnostics.png)

The conflicting $1,200 bill has an out-of-fold prediction of about $504.13 and a residual of about $695.87. This large error is intentionally visible. It dominates the squared error and illustrates the limitations of the provided four inputs.

After evaluation, the final model is fitted using the 26 eligible rows with the training target capping policy. The four original unlabeled examples are then scored:

| vCPU hours | Tier | Load | Traffic (100 GB) | Predicted bill |
| ---: | ---: | ---: | ---: | ---: |
| 75 | 2 | 3 | 4 | $270.62 |
| 125 | 1 | 2 | 5 | $264.00 |
| 195 | 3 | 5 | 9 | $496.64 |
| 65 | 1 | 1 | 2 | $169.82 |

These are predictions only; no actual bills were provided for the four examples.

## Run

```bash
python linear-regression/main.py
```

See the [metrics](./results/metrics.json), [out-of-fold predictions](./results/oof_predictions.csv), [final coefficients](./results/coefficients.csv) and [new predictions](./results/new_bill_predictions.csv).

## Limitations

The inputs and labels are synthetic teaching examples. Tier and load are encoded as ordinal values, which assumes equal effects between successive levels. The linear model does not represent real provider pricing, usage discounts, nonlinear relationships or hidden billing variables. The target is a limited demonstration of least squares, not a practical cloud cost estimator.
