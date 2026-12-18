"""Analytical and integration tests for the three independent labs."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for folder in ("decision-tree", "linear-regression", "logistic-regression"):
    sys.path.insert(0, str(ROOT / folder))

from tree import DecisionTree, gini
from watermelon_data import WatermelonPreprocessor, prepare_labeled as prepare_watermelons
from linear_model import LinearRegression, regression_metrics
from cloud_data import CloudPreprocessor, cap_training_targets, profile_groups
from cloud_data import prepare_labeled as prepare_cloud, TARGET as CLOUD_TARGET
from logistic_model import LogisticRegression, sigmoid, classification_metrics
from passenger_data import PassengerPreprocessor, parse, stratified_split
from passenger_data import prepare_labeled as prepare_passengers, TARGET as PASSENGER_TARGET


def load_csv(folder, filename, **kwargs):
    return pd.read_csv(ROOT / folder / "data" / filename, **kwargs)


def load_metrics(folder):
    return json.loads((ROOT / folder / "results/metrics.json").read_text())


class TreeTests(unittest.TestCase):
    def test_gini(self):
        self.assertEqual(gini([1, 1]), 0.0)
        self.assertEqual(gini([0, 1]), 0.5)
        self.assertEqual(gini([]), 0.0)

    def test_binary_split(self):
        X = [[0, 0], [1, 0], [0, 1], [1, 1]]
        y = [0, 1, 0, 1]
        model = DecisionTree().fit(X, y)
        self.assertEqual(model.root_.feature, 0)
        np.testing.assert_array_equal(model.predict(X), y)

    def test_pure_node(self):
        model = DecisionTree().fit([[0], [1]], [1, 1])
        self.assertIsNone(model.root_.feature)
        np.testing.assert_array_equal(model.predict([[0], [1]]), [1, 1])

    def test_no_valid_split_and_tie(self):
        model = DecisionTree().fit([[1], [1]], [0, 1])
        self.assertIsNone(model.root_.feature)
        self.assertEqual(model.predict([[1]])[0], 0)

    def test_max_depth(self):
        model = DecisionTree(max_depth=0).fit([[0], [1], [1]], [0, 1, 1])
        self.assertIsNone(model.root_.feature)
        np.testing.assert_array_equal(model.predict([[0], [1]]), [1, 1])

    def test_rejects_invalid_input(self):
        with self.assertRaises(ValueError):
            DecisionTree().fit([[2], [0]], [0, 1])
        with self.assertRaises(RuntimeError):
            DecisionTree().predict([[0]])

    def test_watermelon_cleaning(self):
        raw = load_csv("decision-tree", "raw_watermelons.csv")
        df, audit = prepare_watermelons(raw)
        self.assertEqual((audit["raw_rows"], len(df)), (20, 17))
        self.assertEqual(audit["duplicates_removed"], 1)
        self.assertEqual(int(df["ripe"].sum()), 8)

    def test_watermelon_preprocessing_frozen(self):
        raw = load_csv("decision-tree", "raw_watermelons.csv")
        df, _ = prepare_watermelons(raw)
        prep = WatermelonPreprocessor().fit(df.iloc[:12])
        before = deepcopy(prep.fill_)
        X = prep.transform(df.iloc[12:])
        self.assertTrue(np.isin(X, [0, 1]).all())
        self.assertEqual(prep.fill_, before)

    def test_tree_reference_results(self):
        m = load_metrics("decision-tree")
        self.assertEqual(m["eligible_rows"], 17)
        self.assertEqual(m["loo_correct"], 14)
        self.assertEqual(m["conflicting_encoded_patterns"], 1)
        self.assertEqual(m["loo_confusion_matrix"], [[8, 1], [2, 6]])


class LinearTests(unittest.TestCase):
    def test_exact_line(self):
        X = np.arange(5).reshape(-1, 1)
        y = 3 + 2 * X[:, 0]
        model = LinearRegression().fit(X, y)
        np.testing.assert_allclose(model.weights_, [3, 2], atol=1e-10)
        np.testing.assert_allclose(model.predict([[8]]), [19], atol=1e-10)

    def test_rank_deficient_design(self):
        X = [[1, 1], [2, 2], [3, 3]]
        model = LinearRegression().fit(X, [3, 5, 7])
        np.testing.assert_allclose(model.predict(X), [3, 5, 7], atol=1e-10)
        self.assertEqual(model.rank_, 2)

    def test_metrics(self):
        m = regression_metrics([1, 3], [2, 2])
        self.assertEqual(m["mae"], 1.0)
        self.assertEqual(m["rmse"], 1.0)
        self.assertEqual(m["r2"], 0.0)
        self.assertIsNone(regression_metrics([2, 2], [2, 2])["r2"])

    def test_nonfinite_data(self):
        with self.assertRaises(ValueError):
            LinearRegression().fit([[np.nan], [2]], [1, 2])

    def test_target_capping(self):
        y = np.array([10, 11, 12, 13, 100])
        capped, limits = cap_training_targets(y)
        self.assertEqual(y[-1], 100)
        self.assertEqual(capped[-1], limits[1])
        self.assertLess(capped[-1], y[-1])

    def test_cloud_cleaning_and_grouping(self):
        df, audit = prepare_cloud(load_csv("linear-regression", "cloud_bills_raw.csv"))
        self.assertEqual((audit["raw_rows"], len(df)), (28, 26))
        groups = profile_groups(df)
        self.assertEqual(len(groups), 25)
        multi = [g for g in groups if len(g) > 1]
        self.assertEqual(len(multi), 1)
        self.assertEqual(sorted(df.iloc[multi[0]][CLOUD_TARGET]), [498, 1200])
        self.assertEqual(sorted(i for g in groups for i in g), list(range(len(df))))

    def test_cloud_preprocessing_frozen(self):
        df, _ = prepare_cloud(load_csv("linear-regression", "cloud_bills_raw.csv"))
        prep = CloudPreprocessor().fit(df.iloc[:20])
        before = deepcopy(prep.fill_)
        self.assertTrue(np.isfinite(prep.transform(df.iloc[20:]).to_numpy()).all())
        self.assertEqual(prep.fill_, before)

    def test_grouped_evaluation_results(self):
        m = load_metrics("linear-regression")
        self.assertAlmostEqual(m["grouped_oof"]["mae"], 36.977142, places=5)
        self.assertAlmostEqual(m["grouped_oof"]["r2"], 0.473475, places=5)
        self.assertLess(m["grouped_oof"]["rmse"], m["grouped_mean_baseline"]["rmse"])
        predictions = pd.read_csv(ROOT / "linear-regression/results/oof_predictions.csv")
        same_profile = predictions[predictions["actual_usd"].isin([498, 1200])]
        self.assertEqual(same_profile["fold"].nunique(), 1)
        self.assertEqual(same_profile["predicted_usd"].nunique(), 1)


class LogisticTests(unittest.TestCase):
    def test_sigmoid(self):
        np.testing.assert_allclose(sigmoid([-1000, 0, 1000]), [0, 0.5, 1])

    def test_gradient_descent(self):
        X = np.array([[-2], [-1], [1], [2]])
        y = [0, 0, 1, 1]
        model = LogisticRegression(n_iter=1000, l2=0.1).fit(X, y)
        self.assertLess(model.loss_history_[-1], model.loss_history_[0])
        np.testing.assert_array_equal(model.predict(X), y)
        self.assertEqual(len(model.loss_history_), 1001)

    def test_l2_shrinks_weights(self):
        X = [[-2], [-1], [1], [2]]
        y = [0, 0, 1, 1]
        less = LogisticRegression(l2=0.1).fit(X, y)
        more = LogisticRegression(l2=5).fit(X, y)
        self.assertLess(abs(more.weights_[0]), abs(less.weights_[0]))

    def test_metrics_and_auc_ties(self):
        m = classification_metrics([0, 1], [0.5, 0.5])
        self.assertEqual(m["roc_auc"], 0.5)
        self.assertEqual(m["accuracy"], 0.5)
        self.assertEqual(m["recall"], 1.0)

    def test_rejects_one_class(self):
        with self.assertRaises(ValueError):
            LogisticRegression().fit([[0], [1]], [1, 1])

    def test_passenger_cleaning(self):
        df, audit = prepare_passengers(load_csv("logistic-regression", "passenger_flow_raw.csv", dtype=object))
        self.assertEqual((audit["raw_rows"], len(df)), (66, 63))
        self.assertEqual(int(df[PASSENGER_TARGET].sum()), 28)

    def test_passenger_split_and_scaling(self):
        df, _ = prepare_passengers(load_csv("logistic-regression", "passenger_flow_raw.csv", dtype=object))
        train, test = stratified_split(df[PASSENGER_TARGET])
        self.assertEqual((len(train), len(test)), (47, 16))
        self.assertEqual(len(set(train) & set(test)), 0)
        self.assertEqual(int(df.iloc[test][PASSENGER_TARGET].sum()), 7)
        prep = PassengerPreprocessor().fit(df.iloc[train])
        before = prep.mean_.copy()
        np.testing.assert_allclose(prep.transform(df.iloc[train])[["temp", "prev_hour", "prev_week"]].mean(),
                                   [0, 0, 0], atol=1e-12)
        self.assertTrue(np.isfinite(prep.transform(df.iloc[test]).to_numpy()).all())
        pd.testing.assert_series_equal(prep.mean_, before)

    def test_unseen_weather_and_invalid_counts(self):
        raw = load_csv("logistic-regression", "new_passenger_flow.csv", dtype=object).iloc[:1].copy()
        raw.loc[:, "weather"] = "hail"
        raw.loc[:, "prev_hour"] = "-10"
        df = parse(raw)
        self.assertEqual(df["weather"].iloc[0], "other")
        self.assertTrue(pd.isna(df["prev_hour"].iloc[0]))

    def test_logistic_reference_results(self):
        m = load_metrics("logistic-regression")
        self.assertEqual(m["test_rows"], 16)
        self.assertEqual((m["test"]["tn"], m["test"]["tp"]), (9, 7))
        self.assertEqual(m["additional_labeled_examples"]["accuracy"], 1.0)
        self.assertAlmostEqual(m["final_loss"], 0.217972152, places=7)


if __name__ == "__main__":
    unittest.main()
