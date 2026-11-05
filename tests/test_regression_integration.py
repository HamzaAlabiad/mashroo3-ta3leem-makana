"""Integration tests against the real frozen H2 train/validation inputs."""

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.preprocessing.datasets import load_supervised_data
from src.regression.artifact import (
    file_sha256,
    load_baseline_artifact,
    predict_frame,
)
from src.regression.constants import EXPECTED_FILE_SHA256, FEATURES, PREDICTION_POINT
from src.regression.evaluation import regression_metrics


PROJECT = Path(__file__).resolve().parents[1]
ARTIFACT = PROJECT / "outputs" / "artifacts" / "milestone1_ols_pipeline.joblib"
METRICS = PROJECT / "outputs" / "metrics" / "milestone1_metrics.json"


class FrozenDataIntegrationTests(unittest.TestCase):
    def test_hashes_and_partition_contract(self):
        for relative, expected in EXPECTED_FILE_SHA256.items():
            self.assertEqual(file_sha256(PROJECT / relative), expected)
        payload = load_supervised_data("regression")
        self.assertFalse(any(key.endswith("_test") for key in payload))
        self.assertEqual(len(payload["X_train"]), 55299)
        self.assertEqual(len(payload["X_validation"]), 11966)
        self.assertEqual(tuple(payload["X_train"].columns), FEATURES)
        self.assertTrue(payload["X_train"].index.equals(payload["y_train"].index))
        self.assertTrue(payload["X_validation"].index.equals(payload["y_validation"].index))
        self.assertFalse(set(payload["groups_train"]) & set(payload["groups_validation"]))


@unittest.skipUnless(ARTIFACT.exists() and METRICS.exists(), "Run the real experiment first")
class TrainedArtifactIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = load_supervised_data("regression")
        cls.artifact = load_baseline_artifact(ARTIFACT)
        cls.metrics = json.loads(METRICS.read_text(encoding="utf-8"))
        cls.predictions = pd.read_csv(PROJECT / "outputs" / "diagnostics" / "validation_predictions.csv")

    def test_artifact_contains_complete_fitted_pipeline(self):
        model = self.artifact["model"]
        self.assertIsInstance(model, Pipeline)
        self.assertEqual(list(model.named_steps), ["preprocessor", "regressor"])
        check_is_fitted(model)
        self.assertEqual(self.artifact["prediction_point"], PREDICTION_POINT)
        self.assertEqual(self.artifact["model_label"], "Milestone 1 OLS baseline")

    def test_saved_predictions_align_and_recalculate_metrics(self):
        expected_ids = self.payload["X_validation"].index.to_numpy()
        np.testing.assert_array_equal(self.predictions["RowId"].to_numpy(), expected_ids)
        np.testing.assert_allclose(
            self.predictions["actual_adr"],
            self.payload["y_validation"],
            rtol=0,
            atol=1e-12,
        )
        recalculated = regression_metrics(
            self.predictions["actual_adr"], self.predictions["predicted_adr"]
        )
        for metric, value in recalculated.items():
            self.assertAlmostEqual(value, self.metrics["metrics"]["ols"]["validation"][metric], places=10)

    def test_loaded_artifact_predictions_match_saved_predictions(self):
        loaded = predict_frame(self.artifact, self.payload["X_validation"])
        np.testing.assert_allclose(
            loaded,
            self.predictions["predicted_adr"],
            rtol=0,
            atol=1e-10,
        )
        self.assertEqual(self.metrics["artifact"]["maximum_reload_prediction_difference"], 0.0)

    def test_no_test_evaluation_and_all_metrics_are_finite(self):
        self.assertFalse(self.metrics["experiment"]["final_test_evaluated"])
        self.assertFalse(self.metrics["split"]["loader_exposed_test_outputs"])
        for model in self.metrics["metrics"].values():
            for partition in model.values():
                self.assertTrue(all(np.isfinite(value) for value in partition.values()))

    def test_required_outputs_exist_and_are_nonempty(self):
        paths = [
            PROJECT / "outputs" / "artifacts" / "milestone1_ols_metadata.json",
            PROJECT / "outputs" / "artifacts" / "inference_example.json",
            PROJECT / "outputs" / "diagnostics" / "ols_coefficients.csv",
            PROJECT / "outputs" / "diagnostics" / "largest_validation_errors.csv",
            PROJECT / "outputs" / "plots" / "predicted_vs_actual_validation.png",
            PROJECT / "outputs" / "plots" / "residuals_validation.png",
            PROJECT / "outputs" / "plots" / "residual_distribution_validation.png",
        ]
        for path in paths:
            with self.subTest(path=path):
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 100)


if __name__ == "__main__":
    unittest.main()
