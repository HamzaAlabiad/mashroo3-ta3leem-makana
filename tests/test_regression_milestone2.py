"""Contracts for Milestone 2 regression selection and reconstruction."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np
import pandas as pd

from src.preprocessing.datasets import load_supervised_data, load_supervised_test_data
from src.preprocessing.pipelines import make_regression_preprocessor
from src.regression.constants import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES
from src.regression.artifact import (
    load_regression_artifact,
    predict_frame,
    save_regression_artifact,
)
from src.regression.build_milestone2_artifact import (
    build_final_artifact,
    load_frozen_selection,
)
from src.regression.finalize_milestone2 import _freeze_selection
from src.regression.modeling import make_milestone2_pipeline, make_pca_pipeline
from src.regression.train_milestone2 import _select_candidate, _strip_search_prefix
from scripts.predict_milestone2 import load_results_summary


class Milestone2SelectionTests(unittest.TestCase):
    def test_final_test_loader_is_explicit_and_group_disjoint(self):
        development = load_supervised_data("regression")
        final = load_supervised_test_data("regression")
        self.assertFalse(any(key.endswith("_test") for key in development))
        self.assertEqual(len(final["X_test"]), 12065)
        self.assertTrue(final["X_test"].index.equals(final["y_test"].index))
        development_groups = set(development["groups_train"]) | set(
            development["groups_validation"]
        )
        self.assertFalse(development_groups.intersection(set(final["groups_test"])))

    def test_search_parameter_names_are_saved_without_pipeline_prefix(self):
        result = _strip_search_prefix({"regressor__alpha": 10.0, "other": 2})
        self.assertEqual(result, {"alpha": 10.0, "other": 2})

    def test_selection_uses_validation_mae_then_rmse(self):
        rows = [
            {
                "model": "ridge", "variant": "tuned", "parameters": {"alpha": 10.0},
                "mae": 12.0, "mse": 300.0, "rmse": 17.0, "r2": 0.7,
            },
            {
                "model": "random_forest", "variant": "baseline", "parameters": {},
                "mae": 11.0, "mse": 340.0, "rmse": 18.0, "r2": 0.68,
            },
            {
                "model": "hist_gradient_boosting", "variant": "tuned", "parameters": {},
                "mae": 11.0, "mse": 320.0, "rmse": 17.5, "r2": 0.69,
            },
        ]
        selected = _select_candidate(rows)
        self.assertEqual(selected["model"], "hist_gradient_boosting")
        self.assertEqual(selected["variant"], "tuned")

    def test_recorded_parameters_rebuild_each_model_family(self):
        preprocessor = make_regression_preprocessor()
        candidates = {
            "ridge": {"alpha": 10.0, "solver": "lsqr"},
            "random_forest": {
                "n_estimators": 20, "max_depth": 6, "min_samples_leaf": 2,
                "max_features": "sqrt", "max_samples": 0.8,
            },
            "hist_gradient_boosting": {
                "learning_rate": 0.05, "max_iter": 80, "max_leaf_nodes": 15,
                "min_samples_leaf": 10, "l2_regularization": 1.0,
            },
        }
        for name, parameters in candidates.items():
            with self.subTest(model=name):
                model = make_milestone2_pipeline(name, preprocessor, parameters, n_jobs=1)
                self.assertEqual(model.named_steps["regressor"].random_state if name != "ridge" else 42, 42)

    def test_pca_pipeline_is_training_fitted_and_reduces_dimensions(self):
        x = _synthetic_features()
        y = x.select_dtypes(include="number").fillna(0).sum(axis=1)
        model = make_pca_pipeline(
            "ridge",
            make_regression_preprocessor(),
            {"alpha": 1.0, "solver": "lsqr"},
            variance_to_keep=0.95,
        )
        model.fit(x, y)
        transformed = model[:-1].transform(x.iloc[:3])
        self.assertLess(transformed.shape[1], model.named_steps["preprocessor"].transform(x).shape[1])
        self.assertGreaterEqual(model.named_steps["pca"].explained_variance_ratio_.sum(), 0.95)

    def test_selection_is_frozen_without_test_metrics(self):
        validation = {
            "experiment": {"final_test_evaluated": False},
            "selection": {
                "criterion": "validation MAE",
                "model": "random_forest",
                "variant": "baseline",
                "parameters": {"n_estimators": 100},
                "validation_metrics": {"mae": 11.4, "mse": 390.0, "rmse": 19.8, "r2": 0.75},
            },
        }
        pca = {
            "experiment": {"final_test_evaluated": False},
            "comparison": [{
                "model": "random_forest", "variant": "pca",
                "mae": 13.5, "mse": 468.0, "rmse": 21.6, "r2": 0.70,
            }],
        }
        frozen = _freeze_selection(validation, pca)
        self.assertEqual(frozen["model"], "random_forest")
        self.assertTrue(frozen["frozen_before_test"])

    def test_generic_artifact_round_trip_preserves_predictions(self):
        x = _synthetic_features()
        y = x.select_dtypes(include="number").fillna(0).sum(axis=1)
        model = make_milestone2_pipeline(
            "ridge", make_regression_preprocessor(), {"alpha": 1.0, "solver": "lsqr"},
        )
        model.fit(x, y)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "model.joblib"
            save_regression_artifact(
                model, path, {"purpose": "test"},
                model_label="Milestone 2 test model", team_commit="test-revision",
            )
            restored = load_regression_artifact(path)
            np.testing.assert_allclose(
                predict_frame(restored, x.iloc[:3]), model.predict(x.iloc[:3]),
            )

    def test_results_summary_exposes_selection_tuning_and_test_metrics(self):
        summary = load_results_summary()
        self.assertEqual(summary["selection"]["model"], "random_forest")
        self.assertEqual(summary["selection"]["variant"], "baseline")
        self.assertEqual(set(summary["tuning"]), {
            "ridge", "random_forest", "hist_gradient_boosting",
        })
        self.assertEqual(len(summary["model_comparison"]), 7)
        self.assertEqual(len(summary["pca_comparison"]), 4)
        self.assertGreater(summary["final_test_metrics"]["r2"], 0)

    def test_artifact_builder_uses_frozen_selection_without_final_test(self):
        selection = load_frozen_selection()
        self.assertEqual(selection["model"], "random_forest")
        self.assertTrue(selection["frozen_before_test"])
        x = _synthetic_features()
        y = x.select_dtypes(include="number").fillna(0).sum(axis=1)
        development = {
            "X_train": x.iloc[:40],
            "y_train": y.iloc[:40],
            "X_validation": x.iloc[40:],
            "y_validation": y.iloc[40:],
            "preprocessor": make_regression_preprocessor(),
        }
        with TemporaryDirectory() as folder:
            artifact = Path(folder) / "model.joblib"
            example = Path(folder) / "example.json"
            with mock.patch(
                "src.regression.build_milestone2_artifact.load_supervised_data",
                return_value=development,
            ):
                result = build_final_artifact(
                    artifact_path=artifact, example_path=example,
                )
            self.assertFalse(result["final_test_data_read"])
            self.assertEqual(result["reload_prediction_difference"], 0.0)
            self.assertTrue(artifact.is_file())
            self.assertTrue(example.is_file())


def _synthetic_features(rows=60):
    data = {}
    for offset, column in enumerate(NUMERIC_FEATURES):
        data[column] = [(index + offset) % 7 for index in range(rows)]
    data["Children"][min(3, rows - 1)] = np.nan
    for offset, column in enumerate(CATEGORICAL_FEATURES):
        data[column] = [f"{column}_{(index + offset) % 4}" for index in range(rows)]
    return pd.DataFrame(data, columns=FEATURES)


if __name__ == "__main__":
    unittest.main()

