"""Unit contracts for the isolated ADR regression implementation."""

import unittest

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from src.preprocessing.features import PREDICTION_POINT as TEAM_PREDICTION_POINT
from src.preprocessing.pipelines import make_regression_preprocessor
from src.regression.artifact import validate_inference_frame
from src.regression.constants import (
    CATEGORICAL_FEATURES,
    EXCLUDED_LEAKAGE_OR_LATER_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    PREDICTION_POINT,
    TARGET,
)
from src.regression.evaluation import regression_metrics
from src.regression.modeling import (
    make_hist_gradient_boosting_pipeline,
    make_ols_pipeline,
    make_random_forest_pipeline,
    make_ridge_pipeline,
)
from src.regression.train_milestone1 import _segment_metrics
from src.regression.tuning import (
    CV_SPLITS,
    SCORING,
    SEARCH_ITERATIONS,
    group_fold_audit,
    make_search,
)


def synthetic_features(rows=60):
    data = {}
    for offset, column in enumerate(NUMERIC_FEATURES):
        data[column] = [(index + offset) % 7 for index in range(rows)]
    data["Children"][min(3, rows - 1)] = np.nan
    for offset, column in enumerate(CATEGORICAL_FEATURES):
        data[column] = [f"{column}_{(index + offset) % 4}" for index in range(rows)]
    return pd.DataFrame(data, columns=FEATURES)


class MetricTests(unittest.TestCase):
    def test_metrics_match_hand_calculation(self):
        result = regression_metrics([0, 2], [1, 1])
        self.assertEqual(result, {"mae": 1.0, "mse": 1.0, "rmse": 1.0, "r2": 0.0})

    def test_metrics_reject_invalid_alignment_and_nonfinite_values(self):
        with self.assertRaises(ValueError):
            regression_metrics([1, 2], [1])
        with self.assertRaises(ValueError):
            regression_metrics([1, np.nan], [1, 2])

    def test_segment_metrics_use_row_order_not_source_index_labels(self):
        table = pd.DataFrame({"actual_adr": [10.0, 20.0], "predicted_adr": [12.0, 18.0]})
        mask = pd.Series([True, False], index=[101, 205])
        result = _segment_metrics(table, mask)
        self.assertEqual(result["rows"], 1)
        self.assertEqual(result["mae"], 2.0)
        self.assertIsNone(result["r2"])
        with self.assertRaises(ValueError):
            _segment_metrics(table, pd.Series([True]))


class FeatureContractTests(unittest.TestCase):
    def test_approved_prediction_point_and_target(self):
        self.assertEqual(PREDICTION_POINT, TEAM_PREDICTION_POINT)
        self.assertIn("pre-arrival", PREDICTION_POINT.lower())
        self.assertEqual(TARGET, "ADR")
        self.assertEqual(len(FEATURES), 20)

    def test_target_and_later_outcomes_are_not_features(self):
        self.assertNotIn(TARGET, FEATURES)
        self.assertTrue(set(EXCLUDED_LEAKAGE_OR_LATER_FEATURES).isdisjoint(FEATURES))

    def test_inference_schema_reorders_and_rejects_missing_or_extra(self):
        frame = synthetic_features(2)
        reversed_frame = frame.loc[:, list(reversed(FEATURES))]
        checked = validate_inference_frame(reversed_frame)
        self.assertEqual(tuple(checked.columns), FEATURES)
        with self.assertRaisesRegex(ValueError, "Missing"):
            validate_inference_frame(frame.drop(columns=[FEATURES[0]]))
        with self.assertRaisesRegex(ValueError, "extra"):
            validate_inference_frame(frame.assign(ADR=100.0))


class ModelCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = synthetic_features()
        numeric = cls.x[list(NUMERIC_FEATURES)].fillna(0).sum(axis=1)
        cls.y = 50 + 2 * numeric + np.arange(len(cls.x)) % 3

    def test_ols_uses_fresh_unfitted_sparse_preprocessing(self):
        pipeline = make_ols_pipeline(make_regression_preprocessor())
        with self.assertRaises(NotFittedError):
            check_is_fitted(pipeline)
        pipeline.fit(self.x, self.y)
        transformed = pipeline.named_steps["preprocessor"].transform(self.x.iloc[:2])
        self.assertTrue(sparse.issparse(transformed))
        self.assertTrue(np.isfinite(pipeline.predict(self.x.iloc[:2])).all())

    def test_ridge_and_random_forest_accept_team_sparse_output(self):
        for factory in [make_ridge_pipeline, make_random_forest_pipeline]:
            with self.subTest(factory=factory.__name__):
                model = factory(make_regression_preprocessor())
                model.fit(self.x, self.y)
                transformed = model.named_steps["preprocessor"].transform(self.x.iloc[:2])
                self.assertTrue(sparse.issparse(transformed))
                self.assertTrue(np.isfinite(model.predict(self.x.iloc[:2])).all())

        ridge = make_ridge_pipeline(make_regression_preprocessor())
        ridge.fit(self.x, self.y)
        transformed = ridge.named_steps["preprocessor"].transform(self.x.iloc[:2])
        scaled = ridge.named_steps["feature_scaler"].transform(transformed)
        self.assertTrue(sparse.issparse(scaled))
        self.assertFalse(ridge.named_steps["feature_scaler"].with_mean)

    def test_hist_gradient_boosting_uses_separate_dense_categorical_path(self):
        model = make_hist_gradient_boosting_pipeline()
        model.fit(self.x, self.y)
        transformed = model.named_steps["preprocessor"].transform(self.x.iloc[:2])
        self.assertFalse(sparse.issparse(transformed))
        self.assertEqual(transformed.shape[1], len(FEATURES))
        self.assertTrue(np.isfinite(model.predict(self.x.iloc[:2])).all())

    def test_milestone2_factories_apply_requested_parameters(self):
        ridge = make_ridge_pipeline(make_regression_preprocessor(), alpha=10.0)
        forest = make_random_forest_pipeline(
            make_regression_preprocessor(),
            n_estimators=25,
            max_depth=8,
            min_samples_leaf=3,
            max_features="sqrt",
            n_jobs=1,
        )
        boosting = make_hist_gradient_boosting_pipeline(
            learning_rate=0.05,
            max_iter=80,
            max_leaf_nodes=15,
            min_samples_leaf=10,
            l2_regularization=1.0,
        )
        self.assertEqual(ridge.named_steps["regressor"].alpha, 10.0)
        self.assertEqual(forest.named_steps["regressor"].n_estimators, 25)
        self.assertEqual(forest.named_steps["regressor"].max_depth, 8)
        self.assertEqual(forest.named_steps["regressor"].min_samples_leaf, 3)
        self.assertEqual(forest.named_steps["regressor"].max_features, "sqrt")
        self.assertEqual(boosting.named_steps["regressor"].learning_rate, 0.05)
        self.assertEqual(boosting.named_steps["regressor"].max_iter, 80)
        self.assertEqual(boosting.named_steps["regressor"].max_leaf_nodes, 15)


class TuningContractTests(unittest.TestCase):
    def test_group_folds_keep_duplicate_groups_together(self):
        groups = np.repeat(np.arange(12), 2)
        audit = group_fold_audit(groups)
        self.assertEqual(len(audit), CV_SPLITS)
        self.assertEqual(sum(row["validation_rows"] for row in audit), len(groups))

    def test_searches_use_group_cv_and_mae_refit(self):
        preprocessor = make_regression_preprocessor()
        for name in ["ridge", "random_forest", "hist_gradient_boosting"]:
            with self.subTest(model=name):
                search = make_search(name, preprocessor)
                self.assertIsInstance(search.cv, type(make_search("ridge", preprocessor).cv))
                self.assertEqual(search.cv.n_splits, CV_SPLITS)
                self.assertEqual(search.scoring, SCORING)
                self.assertTrue(search.refit)
                if hasattr(search, "n_iter"):
                    self.assertEqual(search.n_iter, SEARCH_ITERATIONS[name])


if __name__ == "__main__":
    unittest.main()
