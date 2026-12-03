"""Verify an installed RustScore wheel against the catalog and reference metrics."""

import importlib
import importlib.util
import json
import math
from pathlib import Path
import unittest

import rustscore


CATALOG = Path(__file__).resolve().parents[1] / "catalog" / "metrics.json"


class InstalledRustScore(unittest.TestCase):
    def assert_result(self, actual, expected, abs_tol=1e-10):
        if isinstance(expected, str) and expected in {"Infinity", "-Infinity", "NaN"}:
            expected = float(expected)
        if hasattr(expected, "tolist"):
            expected = expected.tolist()
        if isinstance(expected, (list, tuple)):
            self.assertIsInstance(actual, (list, tuple))
            self.assertEqual(len(actual), len(expected))
            for actual_item, expected_item in zip(actual, expected):
                self.assert_result(actual_item, expected_item, abs_tol)
        elif isinstance(expected, float) and math.isnan(expected):
            self.assertTrue(math.isnan(actual), f"{actual!r} is not NaN")
        elif isinstance(expected, (int, float)):
            if math.isnan(expected):
                self.assertTrue(math.isnan(actual))
                return
            self.assertTrue(
                math.isclose(actual, expected, rel_tol=1e-9, abs_tol=abs_tol),
                f"{actual!r} differs from {expected!r}",
            )
        else:
            self.assertEqual(actual, expected)

    def test_catalog_examples_and_aliases(self):
        for metric in json.loads(CATALOG.read_text(encoding="utf-8")):
            family = importlib.import_module(f"rustscore.{metric['family']}")
            example = metric["example"]
            arguments = ("y_true", "y_pred")[:len(metric.get("arguments", (None, None)))]
            inputs = [example[key] for key in arguments]
            for name in [metric["id"], *metric.get("aliases", [])]:
                with self.subTest(family=metric["family"], name=name):
                    function = getattr(family, name)
                    result = function(*inputs, **example["options"])
                    tolerance = example.get("abs_tol", 1e-10)
                    self.assert_result(result, example["expected"], tolerance)
                    top_level = getattr(rustscore, name)
                    self.assert_result(top_level(*inputs, **example["options"]),
                                       example["expected"], tolerance)

    def test_documented_imports(self):
        from rustscore import classification as rs
        from rustscore.classification import accuracy_score
        from rustscore.regression import mean_absolute_error

        self.assertEqual(rs.accuracy_score(y_true=[1, 0], y_pred=[1, 0]), 1.0)
        self.assertEqual(accuracy_score(y_true=[1, 0], y_pred=[1, 0]), 1.0)
        self.assert_result(mean_absolute_error(y_true=[1, 2, 3], y_pred=[1, 2, 4]), 1 / 3)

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

    def test_pass_at_k_matches_small_combinations(self):
        for attempts in range(1, 11):
            for passed in range(attempts + 1):
                for k in range(1, attempts + 1):
                    expected = 1.0 - math.comb(attempts - passed, k) / math.comb(attempts, k)
                    self.assert_result(rustscore.pass_at_k([passed], [attempts], k=k), expected)

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn is not installed")
    def test_sklearn_threshold_and_gain_scores(self):
        from sklearn import metrics

        truth = [0, 1, 0, 1, 0, 1]
        scores = [0.1, 0.7, 0.8, 0.95, 0.8, 0.1]
        weights = [1.0, 0.5, 0.25, 2.0, 1.5, 0.75]
        self.assert_result(
            rustscore.confusion_matrix_at_thresholds(truth, scores, sample_weight=weights),
            list(metrics.confusion_matrix_at_thresholds(truth, scores, sample_weight=weights)),
        )
        for prune in (False, True):
            self.assert_result(
                rustscore.det_curve(truth, scores, sample_weight=weights, drop_intermediate=prune),
                list(metrics.det_curve(truth, scores, sample_weight=weights, drop_intermediate=prune)),
            )
        relevance = [[3, 1, 2], [0, 0, 0]]
        ranked = [[0.2, 0.9, 0.9], [0.0, 0.0, 1.0]]
        for actual, expected in ((rustscore.dcg_score, metrics.dcg_score),
                                 (rustscore.ndcg_score, metrics.ndcg_score)):
            self.assert_result(actual(relevance, ranked, k=2), expected(relevance, ranked, k=2))

    def test_multilabel_indicator_matrices(self):
        classification = rustscore.classification
        truth = [[True, False, True], [False, True, False]]
        prediction = [[True, True, False], [False, True, False]]
        self.assert_result(rustscore.accuracy_score(truth, prediction), 0.5)
        self.assert_result(rustscore.hamming_loss(truth, prediction), 1 / 3)
        self.assert_result(rustscore.f1_score(truth, prediction), 2 / 3)
        self.assert_result(rustscore.f1_score(truth, prediction, average="samples"), 0.75)

        truth.append([False, False, False])
        prediction.append([False, False, False])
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

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn is not installed")
    def test_sklearn_pairwise_and_cluster_outputs(self):
        from sklearn import metrics
        from sklearn.metrics import pairwise

        clustering_outputs = {"silhouette_samples", "pair_confusion_matrix"}
        for metric in json.loads(CATALOG.read_text(encoding="utf-8")):
            family, name = metric["family"], metric["id"]
            references = metric.get("upstream", {"sklearn": [name]}).get("sklearn", [])
            if references and (family == "pairwise" or (family == "clustering" and name in clustering_outputs)):
                with self.subTest(metric=name, case="catalog"):
                    example = metric["example"]
                    actual = getattr(getattr(rustscore, family), name)
                    reference = getattr(pairwise if family == "pairwise" else metrics, references[0])
                    args = example["y_true"], example["y_pred"]
                    self.assert_result(actual(*args, **example["options"]),
                                       reference(*args, **example["options"]))

        x = [[0, 0], [0.3, 1.2], [0.7, 0.1]]
        y = [[0.2, 0.9], [0.15, 0]]
        for name, options in [
            ("euclidean_distances", {"squared": True}),
            ("cosine_distances", {}),
            ("polynomial_kernel", {"degree": 2.5, "gamma": 0.75, "coef0": 0.2}),
            ("sigmoid_kernel", {"gamma": 1.3, "coef0": -0.4}),
            ("rbf_kernel", {"gamma": 0.23}),
            ("laplacian_kernel", {"gamma": 0.32}),
            ("chi2_kernel", {"gamma": 0.43}),
        ]:
            with self.subTest(metric=name, case="rectangular"):
                self.assert_result(getattr(rustscore.pairwise, name)(x, y, **options),
                                   getattr(pairwise, name)(x, y, **options))

        nan = float("nan")
        x = [[nan, nan], [1, nan], [1, 2]]
        self.assert_result(rustscore.pairwise.nan_euclidean_distances(x, y),
                           pairwise.nan_euclidean_distances(x, y))
        features, labels = [[0, 0], [0, 3], [1, 0], [4, 4], [5, 3], [12, 1]], [1, 1, 1, 2, 2, 9]
        self.assert_result(rustscore.clustering.silhouette_samples(features, labels, metric="manhattan"),
                           metrics.silhouette_samples(features, labels, metric="manhattan"))
        truth, prediction = [0, 0, 0, 1, 1, 2], [8, 8, 9, 9, 9, 9]
        expected = metrics.pair_confusion_matrix(truth, prediction)
        self.assertNotEqual(expected[0, 1], expected[1, 0])
        self.assert_result(rustscore.clustering.pair_confusion_matrix(truth, prediction), expected)


    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn is not installed")
    def test_sklearn_probability_and_ranking(self):
        import numpy as np
        from sklearn import metrics

        classification = rustscore.classification
        truth = [0, 1, 0, 1, 0]
        scores = [0.5, 0.5, 0.1, 0.9, 0.99]
        weights = [2, 1, 3, 4, 0]
        for name in ("brier_score_loss", "roc_auc_score", "average_precision_score"):
            with self.subTest(metric=name, mode="binary"):
                self.assert_result(
                    getattr(classification, name)(truth, scores, sample_weights=weights),
                    getattr(metrics, name)(truth, scores, sample_weight=weights),
                )
        self.assert_result(
            classification.roc_curve(truth, scores, sample_weights=weights),
            list(metrics.roc_curve(truth, scores, sample_weight=weights, drop_intermediate=False)),
        )
        self.assert_result(
            classification.precision_recall_curve(truth, scores, sample_weights=weights),
            list(metrics.precision_recall_curve(truth, scores, sample_weight=weights)),
        )

        indicators = [[1, 0, 1], [0, 1, 0], [1, 0, 0], [0, 1, 1]]
        scores = [[0.5, 0.5, 0.2], [0.2, 0.3, 0.3], [0.7, 0.1, 0.7], [0.4, 0.4, 0.9]]
        weights = [2, 1, 4, 3]
        for name in ("coverage_error", "label_ranking_average_precision_score", "label_ranking_loss"):
            with self.subTest(metric=name, mode="multilabel"):
                self.assert_result(
                    getattr(classification, name)(indicators, scores, sample_weights=weights),
                    getattr(metrics, name)(indicators, scores, sample_weight=weights),
                )
        for name in ("roc_auc_score", "average_precision_score"):
            for average in ("micro", "macro", "weighted", "samples", None):
                with self.subTest(metric=name, mode="multilabel", average=average):
                    self.assert_result(
                        getattr(classification, name)(
                            indicators, scores, sample_weights=weights, average=average or "none",
                        ),
                        getattr(metrics, name)(indicators, scores, sample_weight=weights, average=average),
                    )

        truth = [0, 1, 2, 0, 1, 2]
        probabilities = [
            [0.5, 0.4, 0.1], [0.1, 0.6, 0.3], [0.3, 0.2, 0.5],
            [0.3, 0.5, 0.2], [0.2, 0.4, 0.4], [0.1, 0.4, 0.5],
        ]
        weights = [1, 2, 3, 4, 5, 6]
        self.assert_result(
            classification.roc_auc_score(truth, probabilities, sample_weights=weights, average="weighted"),
            metrics.roc_auc_score(
                truth, probabilities, sample_weight=weights, average="weighted", multi_class="ovr",
            ),
        )

        truth = np.array([0, 0, 0, 1])
        probabilities = np.array([[0.90, 0.10], [0.22, 0.78], [0.68, 0.32], [0.40, 0.60]])
        weights = np.array([1, 2, 4, 3])
        predictions = probabilities.argmax(axis=1)
        confidence = probabilities.max(axis=1)
        expected = 0.0
        for in_bin in (confidence <= 0.75, confidence > 0.75):
            bin_weights = weights[in_bin]
            accuracy = metrics.accuracy_score(truth[in_bin], predictions[in_bin], sample_weight=bin_weights)
            mean_confidence = np.average(confidence[in_bin], weights=bin_weights)
            expected += bin_weights.sum() / weights.sum() * abs(accuracy - mean_confidence)
        self.assert_result(
            classification.expected_calibration_error(truth, probabilities, n_bins=4, sample_weights=weights),
            expected,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
