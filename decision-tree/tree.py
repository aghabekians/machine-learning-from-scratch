"""Binary decision tree classifier using Gini impurity."""

from dataclasses import dataclass
import numpy as np


def gini(y):
    if len(y) == 0:
        return 0.0
    p = np.mean(y)
    return float(2 * p * (1 - p))


@dataclass
class Node:
    label: int
    samples: int
    positives: int
    impurity: float
    feature: int | None = None
    left: 'Node | None' = None
    right: 'Node | None' = None


class DecisionTree:
    def __init__(self, max_depth=4):
        if not isinstance(max_depth, int) or max_depth < 0:
            raise ValueError("max_depth must be a nonnegative integer.")
        self.max_depth = max_depth

    @staticmethod
    def _check_X(X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or not X.size or not np.isin(X, [0, 1]).all():
            raise ValueError("Expected a nonempty binary feature matrix.")
        return X

    def fit(self, X, y):
        X = self._check_X(X)
        y = np.asarray(y)
        if y.shape != (len(X),) or not np.isin(y, [0, 1]).all():
            raise ValueError("Expected one binary label per row.")
        self.n_features_ = X.shape[1]
        self.root_ = self._build(X, y, list(range(X.shape[1])), 0)
        return self

    def _build(self, X, y, features, depth):
        impurity = gini(y)
        node = Node(int(y.mean() > 0.5), len(y), int(y.sum()), impurity)
        if impurity == 0 or not features or depth >= self.max_depth:
            return node

        best_feature, best_impurity = None, impurity
        for feature in features:
            left = X[:, feature] == 0
            if not left.any() or left.all():
                continue
            weighted = (left.mean() * gini(y[left])
                        + (~left).mean() * gini(y[~left]))
            if weighted < best_impurity - 1e-12:
                best_feature, best_impurity = feature, weighted

        if best_feature is None:
            return node

        remaining = [f for f in features if f != best_feature]
        left = X[:, best_feature] == 0
        node.feature = best_feature
        node.left = self._build(X[left], y[left], remaining, depth + 1)
        node.right = self._build(X[~left], y[~left], remaining, depth + 1)
        return node

    def predict(self, X):
        if not hasattr(self, "root_"):
            raise RuntimeError("Fit the tree first.")
        X = self._check_X(X)
        if X.shape[1] != self.n_features_:
            raise ValueError("Unexpected number of features.")
        predictions = []
        for row in X:
            node = self.root_
            while node.feature is not None:
                node = node.left if row[node.feature] == 0 else node.right
            predictions.append(node.label)
        return np.array(predictions)

    def describe(self, feature_names):
        def walk(node, indent="", branch=""):
            if node.feature is None:
                return [f"{indent}{branch}class={node.label} (n={node.samples})"]
            name = feature_names[node.feature]
            return ([f"{indent}{branch}{name} (Gini={node.impurity:.3f}, n={node.samples})"]
                    + walk(node.left, indent + "  ", "0 -> ")
                    + walk(node.right, indent + "  ", "1 -> "))
        return "\n".join(walk(self.root_))
