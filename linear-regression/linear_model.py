"""Ordinary least squares with an intercept, implemented using NumPy."""

import numpy as np


class LinearRegression:
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or not X.size or y.shape != (len(X),):
            raise ValueError("Expected a feature matrix and one target per row.")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("Training values must be finite.")
        design = np.column_stack((np.ones(len(X)), X))
        # Solving the least-squares system avoids explicitly inverting X.T @ X.
        self.weights_, _, self.rank_, _ = np.linalg.lstsq(design, y, rcond=None)
        return self

    def predict(self, X):
        if not hasattr(self, "weights_"):
            raise RuntimeError("Fit the model first.")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2 or X.shape[1] != len(self.weights_) - 1 or not np.isfinite(X).all():
            raise ValueError("Expected a finite matrix with the fitted feature count.")
        return self.weights_[0] + X @ self.weights_[1:]


def regression_metrics(y, prediction):
    y, prediction = np.asarray(y, dtype=float), np.asarray(prediction, dtype=float)
    if y.ndim != 1 or not len(y) or y.shape != prediction.shape:
        raise ValueError("Expected equal nonempty target and prediction vectors.")
    if not np.isfinite(y).all() or not np.isfinite(prediction).all():
        raise ValueError("Evaluation values must be finite.")
    residual = y - prediction
    mse = float(np.mean(residual ** 2))
    total = np.sum((y - y.mean()) ** 2)
    return {"mae": float(np.mean(np.abs(residual))), "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "r2": float(1 - np.sum(residual ** 2) / total) if total > 0 else None}
