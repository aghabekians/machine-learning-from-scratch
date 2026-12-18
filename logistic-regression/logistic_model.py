"""Binary logistic regression with L2 regularization and gradient descent."""

import numpy as np


def sigmoid(z):
    # exp(-logaddexp(0, -z)) is stable even for extreme logits.
    return np.exp(-np.logaddexp(0, -np.asarray(z, dtype=float)))


class LogisticRegression:
    def __init__(self, lr=0.1, n_iter=3000, l2=1.0):
        if not np.isfinite(lr) or lr <= 0 or not isinstance(n_iter, int) or n_iter <= 0:
            raise ValueError("Learning rate and iteration count must be positive.")
        if not np.isfinite(l2) or l2 < 0:
            raise ValueError("L2 must be finite and nonnegative.")
        self.lr, self.n_iter, self.l2 = lr, n_iter, l2

    def _loss(self, X, y):
        z = X @ self.weights_ + self.bias_
        # Binary cross-entropy in logit space; do not regularize the intercept.
        return float(np.mean(np.logaddexp(0, z) - y * z)
                     + self.l2 * np.sum(self.weights_ ** 2) / (2 * len(y)))

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        if X.ndim != 2 or not X.size or not np.isfinite(X).all():
            raise ValueError("Expected a nonempty finite feature matrix.")
        if y.shape != (len(X),) or not np.array_equal(np.unique(y), [0, 1]):
            raise ValueError("Both binary classes are required.")
        self.weights_ = np.zeros(X.shape[1])
        self.bias_ = 0.0
        self.loss_history_ = [self._loss(X, y)]
        for _ in range(self.n_iter):
            error = sigmoid(X @ self.weights_ + self.bias_) - y
            dw = (X.T @ error + self.l2 * self.weights_) / len(y)
            db = error.mean()
            self.weights_ -= self.lr * dw
            self.bias_ -= self.lr * db
            # Record the complete objective at the same, updated parameters.
            self.loss_history_.append(self._loss(X, y))
        if not np.isfinite(self.loss_history_).all():
            raise ValueError("Training diverged; try a smaller learning rate.")
        return self

    def predict_proba(self, X):
        if not hasattr(self, "weights_"):
            raise RuntimeError("Fit the model first.")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != len(self.weights_) or not np.isfinite(X).all():
            raise ValueError("Expected a finite matrix with the fitted feature count.")
        return sigmoid(X @ self.weights_ + self.bias_)

    def predict(self, X, threshold=0.5):
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1.")
        return (self.predict_proba(X) >= threshold).astype(int)


def classification_metrics(y, scores, threshold=0.5):
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    if (y.ndim != 1 or y.shape != scores.shape or not len(y)
            or not np.isin(y, [0, 1]).all() or not np.isfinite(scores).all()
            or not ((scores >= 0) & (scores <= 1)).all()):
        raise ValueError("Expected aligned binary targets and probabilities.")
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")
    pred = scores >= threshold
    tn = int(((y == 0) & ~pred).sum())
    fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    tp = int(((y == 1) & pred).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    # Pairwise ranking probability, with half credit for ties.
    positive, negative = scores[y == 1], scores[y == 0]
    auc = None
    if len(positive) and len(negative):
        diff = positive[:, None] - negative
        auc = float(np.mean((diff > 0) + 0.5 * (diff == 0)))
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "accuracy": (tn + tp) / len(y), "precision": precision,
            "recall": recall, "f1": f1, "roc_auc": auc}
