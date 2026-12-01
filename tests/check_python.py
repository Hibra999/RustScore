"""Verify an installed RustScore wheel against the catalog and reference metrics."""

import importlib.util
import json
import math
from pathlib import Path
import unittest

import rustscore


CATALOG = Path(__file__).resolve().parents[1] / "catalog" / "metrics.json"


class InstalledRustScore(unittest.TestCase):
    def assert_result(self, actual, expected):
        if hasattr(expected, "tolist"):
            expected = expected.tolist()
        if isinstance(expected, list):
            self.assertIsInstance(actual, (list, tuple))
            self.assertEqual(len(actual), len(expected))
            for actual_item, expected_item in zip(actual, expected):
                self.assert_result(actual_item, expected_item)
        elif isinstance(expected, (int, float)):
            self.assertTrue(
                math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-10),
                f"{actual!r} differs from {expected!r}",
            )
        else:
            self.assertEqual(actual, expected)

    def test_catalog_examples_and_aliases(self):
        for metric in json.loads(CATALOG.read_text(encoding="utf-8")):
            family = getattr(rustscore, metric["family"])
            example = metric["example"]
            for name in [metric["id"], *metric.get("aliases", [])]:
                with self.subTest(family=metric["family"], name=name):
                    function = getattr(family, name)
                    result = function(example["y_true"], example["y_pred"], **example["options"])
                    self.assert_result(result, example["expected"])
                    top_level = getattr(rustscore, name)
                    self.assert_result(top_level(example["y_true"], example["y_pred"], **example["options"]),
                                       example["expected"])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy is not installed")
    def test_numpy_rectangular_noncontiguous_arrays(self):
        import numpy as np

        grid = np.arange(30, dtype=np.float64).reshape(5, 6)
        truth = grid[::2, 1:5:2]
        prediction = (grid + np.arange(6))[::2, 1:5:2]
        self.assertEqual(truth.shape, (3, 2))
        self.assertFalse(truth.flags.c_contiguous)
        self.assertFalse(prediction.flags.c_contiguous)
        actual = rustscore.regression.mean_absolute_error(
            truth, prediction, multioutput="raw_values", sample_weights=np.array([2, 3, 1])
        )
        self.assert_result(actual, [1.0, 3.0])
        self.assert_result(rustscore.regression.mean_squared_error(truth, prediction, method="none"),
                           [[1.0, 9.0], [1.0, 9.0], [1.0, 9.0]])

    def test_invalid_inputs(self):
        calls = [
            (rustscore.regression.mean_absolute_error, [1, 2], [3], {}),
            (rustscore.regression.mean_squared_error, [[1], [2, 3]], [[1], [2, 3]], {}),
            (rustscore.regression.mean_squared_error, [float("nan")], [1], {}),
            (rustscore.regression.adjusted_r_squared, [1, 2], [1, 2], {"n_features": 1}),
            (rustscore.classification.log_loss, [0], [[0.7, 0.7]], {"labels": [0, 1]}),
            (rustscore.classification.f1_score, [0, 1, 2], [0, 1, 2], {"average": "binary"}),
            (rustscore.segmentation.dice_score, [[0, 1]], [[0], [1]], {}),
        ]
        for function, truth, prediction, options in calls:
            with self.subTest(function=function.__name__), self.assertRaises(ValueError):
                function(truth, prediction, **options)

    def test_multilabel_indicator_matrices(self):
        truth = [[True, False, True], [False, True, False]]
        prediction = [[True, True, False], [False, True, False]]
        self.assert_result(rustscore.accuracy_score(truth, prediction), 0.5)
        self.assert_result(rustscore.hamming_loss(truth, prediction), 1 / 3)
        self.assert_result(rustscore.f1_score(truth, prediction), 2 / 3)
        self.assert_result(rustscore.f1_score(truth, prediction, average="samples"), 0.75)

    def test_multilabel_indicator_matrices(self):
        classification = rustscore.classification
        truth = [[True, False, True], [False, True, False], [False, False, False]]
        prediction = [[True, True, False], [False, True, False], [False, False, False]]
        weights = [2, 1, 3]
        self.assert_result(classification.accuracy_score(truth, prediction), 2 / 3)
        self.assertEqual(classification.accuracy_score(truth, prediction, normalize=False), 2)
        self.assert_result(classification.hamming_loss(truth, prediction), 2 / 9)
        self.assert_result(classification.precision_score(truth, prediction, sample_weights=weights), 3 / 5)
        self.assert_result(classification.recall_score(truth, prediction, average="macro"), 2 / 3)
        self.assert_result(classification.f1_score(truth, prediction, average="samples", sample_weights=weights), 1 / 3)
        self.assert_result(classification.fbeta_score(truth, prediction, beta=2, average="none", sample_weights=weights), [1, 5 / 7, 0])
        self.assert_result(classification.jaccard_score(truth, prediction, average="weighted", sample_weights=weights), 7 / 15)
        with self.assertRaises(ValueError):
            classification.f1_score(truth, prediction, average="binary")

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn is not installed")
    def test_sklearn_regression(self):
        from sklearn import metrics

        regression = rustscore.regression
        truth, prediction, weights = [1, 3, 10, 4], [0.8, 3.5, 9, 6], [1, 2, 1, 3]
        pairs = [
            (regression.mean_absolute_error, metrics.mean_absolute_error, {}, {}),
            (regression.mean_squared_error, metrics.mean_squared_error, {}, {}),
            (regression.mean_squared_log_error, metrics.mean_squared_log_error, {"epsilon": 0}, {}),
            (regression.r_squared, metrics.r2_score, {}, {}),
            (regression.explained_variance, metrics.explained_variance_score, {}, {}),
            (regression.mean_tweedie_deviance, metrics.mean_tweedie_deviance,
             {"p": 1, "safe_log": False}, {"power": 1}),
            (regression.mean_pinball_loss, metrics.mean_pinball_loss, {"tau": 0.25}, {"alpha": 0.25}),
        ]
        for actual, reference, arguments, reference_arguments in pairs:
            with self.subTest(metric=actual.__name__):
                self.assert_result(actual(truth, prediction, sample_weights=weights, **arguments),
                                   reference(truth, prediction, sample_weight=weights, **reference_arguments))
        self.assert_result(regression.root_mean_squared_error(truth, prediction, sample_weights=weights),
                           math.sqrt(metrics.mean_squared_error(truth, prediction, sample_weight=weights)))
        self.assert_result(regression.mean_absolute_percentage_error(truth, prediction, epsilon=0),
                           100 * metrics.mean_absolute_percentage_error(truth, prediction))

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn is not installed")
    def test_sklearn_classification_and_clustering(self):
        from sklearn import metrics

        classification = rustscore.classification
        truth, prediction = [0, 0, 0, 1, 1, 2, 2], [0, 1, 0, 2, 1, 2, 0]
        weights = [1, 2, 1, 3, 2, 3, 1]
        pairs = [
            (classification.precision_score, metrics.precision_score, {"average": "macro"}, {"average": "macro"}),
            (classification.recall_score, metrics.recall_score, {"average": "none"}, {"average": None}),
            (classification.f1_score, metrics.f1_score, {"average": "weighted"}, {"average": "weighted"}),
            (classification.fbeta_score, metrics.fbeta_score,
             {"beta": 2, "average": "micro"}, {"beta": 2, "average": "micro"}),
            (classification.jaccard_score, metrics.jaccard_score, {"average": "macro"}, {"average": "macro"}),
            (classification.balanced_accuracy, metrics.balanced_accuracy_score,
             {"adjusted": True}, {"adjusted": True}),
            (classification.cohens_kappa, metrics.cohen_kappa_score,
             {"weights": "quadratic"}, {"weights": "quadratic"}),
            (classification.matthews_correlation_coefficient, metrics.matthews_corrcoef,
             {"average": "global"}, {}),
        ]
        for actual, reference, arguments, reference_arguments in pairs:
            with self.subTest(metric=actual.__name__):
                self.assert_result(actual(truth, prediction, sample_weights=weights, **arguments),
                                   reference(truth, prediction, sample_weight=weights, **reference_arguments))

        self.assert_result(classification.confusion_matrix(truth, prediction),
                           metrics.confusion_matrix(truth, prediction))
        scores = [[0.5, 0.25, 0.25], [0.25, 0.25, 0.5], [0.2, 0.5, 0.3]]
        self.assert_result(classification.log_loss([0, 1, 2], scores), metrics.log_loss([0, 1, 2], scores))
        self.assert_result(classification.top_k_accuracy([0, 1, 2], scores, k=2),
                           metrics.top_k_accuracy_score([0, 1, 2], scores, k=2))

        clustering = rustscore.clustering
        for actual, reference in [
            (clustering.adjusted_rand_index, metrics.adjusted_rand_score),
            (clustering.adjusted_mutual_info_score, metrics.adjusted_mutual_info_score),
        ]:
            with self.subTest(metric=actual.__name__):
                self.assert_result(actual(truth, prediction), reference(truth, prediction))
        self.assert_result(
            clustering.normalized_mutual_info_score(truth, prediction, average_method="geometric"),
            metrics.normalized_mutual_info_score(truth, prediction, average_method="geometric"),
        )
        features, labels = [[0], [2], [10], [12], [14]], [0, 0, 1, 1, 1]
        self.assert_result(clustering.silhouette_score(features, labels), metrics.silhouette_score(features, labels))
        self.assert_result(clustering.calinski_harabasz_index(features, labels),
                           metrics.calinski_harabasz_score(features, labels))
        self.assert_result(clustering.davies_bouldin_index(features, labels),
                           metrics.davies_bouldin_score(features, labels))


if __name__ == "__main__":
    unittest.main(verbosity=2)
