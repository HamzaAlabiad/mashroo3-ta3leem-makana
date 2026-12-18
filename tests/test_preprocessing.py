"""Policy and preprocessing contracts; no predictive models are trained."""

import unittest
import hashlib
import io
from pathlib import Path
import warnings
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from src.data.load_data import load_h2
from src.preprocessing import data_policies as rules
from src.preprocessing import features
from src.preprocessing.datasets import (
    _csv_signature,
    _validate_membership,
    load_clustering_data,
    load_supervised_data,
)
from src.preprocessing.policies import apply_category_replacements, prepare_task_rows


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({
            "Adults": [2, 0, 1, 1, 1],
            "Children": [0, 0, pd.NA, 0, 0],
            "Babies": [0, 0, 0, 0, 0],
            "StaysInWeekNights": [1, 0, 1, pd.NA, 1],
            "StaysInWeekendNights": [0, 0, 0, 0, 0],
            "ADR": [0, 10, np.nan, 20, np.inf],
            "IsCanceled": [0, 1, 0, 2, pd.NA],
            "Country": ["NULL", "PRT", "PRT", "PRT", "PRT"],
            "Agent": ["NULL", "9", "9", "9", "9"],
            "Company": ["NULL", "40", "40", "40", "40"],
        }, index=[8455, 20, 30, 40, 50])

    def test_category_replacements_preserve_input_and_identity(self):
        original = self.data.copy(deep=True)
        prepared = apply_category_replacements(self.data)
        pd.testing.assert_frame_equal(self.data, original)
        self.assertIsNot(prepared, self.data)
        self.assertTrue(prepared.index.equals(self.data.index))
        self.assertEqual(prepared.columns.tolist(), self.data.columns.tolist())
        self.assertEqual(prepared.loc[8455, "Country"], "Unknown")
        self.assertEqual(prepared.loc[8455, "Agent"], "Not applicable")
        self.assertEqual(prepared.loc[8455, "Company"], "Not applicable")
        pd.testing.assert_frame_equal(
            apply_category_replacements(self.data[["Adults"]]), self.data[["Adults"]],
        )

    def test_regression_requires_target_but_keeps_zero_records(self):
        selected, audit = prepare_task_rows(self.data, "regression")
        self.assertEqual(selected.index.tolist(), [8455, 20, 40])
        self.assertEqual(selected.loc[8455, "ADR"], 0)
        self.assertEqual(audit.index.tolist(), self.data.index.tolist())
        self.assertEqual(int((~audit.included).sum()), 2)

    def test_classification_does_not_filter_using_adr(self):
        changed = self.data.copy()
        changed.loc[30, "ADR"] = 5400
        selected, audit = prepare_task_rows(changed, "classification")
        self.assertEqual(selected.index.tolist(), [8455, 20, 30])
        self.assertFalse(audit.loc[40, "included"])
        self.assertFalse(audit.loc[50, "included"])

    def test_clustering_counts_missing_before_imputation_and_audits_overlap(self):
        selected, audit = prepare_task_rows(self.data, "clustering")
        self.assertEqual(selected.index.tolist(), [8455, 50])
        self.assertIn("guest_total_below_minimum", audit.loc[20, "exclusion_reason"])
        self.assertIn("night_total_below_minimum", audit.loc[20, "exclusion_reason"])
        self.assertEqual(int((~audit.included).sum()), 3)
        self.assertEqual(audit.loc[30, "exclusion_reason"], "unknown_guest_total")
        self.assertEqual(audit.loc[40, "exclusion_reason"], "unknown_night_total")

    def test_clustering_ignores_outcomes(self):
        selected, _ = prepare_task_rows(self.data, "clustering")
        changed = self.data.copy()
        changed["ADR"] = np.nan
        changed["IsCanceled"] = pd.NA
        changed_selected, _ = prepare_task_rows(changed, "clustering")
        self.assertTrue(selected.index.equals(changed_selected.index))

    def test_fixture_indices_do_not_activate_source_flags(self):
        _, audit = prepare_task_rows(self.data, "regression")
        self.assertTrue(audit.review_flag.eq("").all())
        self.assertTrue(audit.source_row_id.isna().all())
        ids = pd.Series([8455, 100, 101, 102, 103], index=self.data.index)
        _, explicit = prepare_task_rows(self.data, "regression", ids)
        self.assertIn("5400", explicit.loc[8455, "review_flag"])
        self.assertTrue(explicit.source_row_id.tolist() == ids.tolist())

    def test_bad_ids_and_ambiguous_indices_fail_clearly(self):
        with self.assertRaises(ValueError):
            prepare_task_rows(self.data, "other")
        with self.assertRaises(ValueError):
            prepare_task_rows(self.data, "regression", [0, 0, 1, 2, 3])
        with self.assertRaises(ValueError):
            prepare_task_rows(self.data, "regression", pd.Series(range(5)))
        duplicate = self.data.copy()
        duplicate.index = [1, 1, 2, 3, 4]
        with self.assertRaises(ValueError):
            prepare_task_rows(duplicate, "regression")


class IntegratedPreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.project = Path(__file__).resolve().parents[1]
        cls.protected = [cls.project / "data/H2.csv", cls.project / "data/split_membership.csv"]
        cls.before_hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in cls.protected]
        cls.source = load_h2()
        cls.source.index.name = "RowId"
        cls.membership = pd.read_csv(cls.protected[1])
        cls.supervised = {task: load_supervised_data(task) for task in ["regression", "classification"]}
        cls.clustering = load_clustering_data()

    @classmethod
    def tearDownClass(cls):
        after = [hashlib.sha256(path.read_bytes()).hexdigest() for path in cls.protected]
        if cls.before_hashes != after:
            raise AssertionError("Raw data or saved splits changed.")

    @staticmethod
    def dense(value):
        return value.toarray() if sparse.issparse(value) else np.asarray(value)

    def test_loaders_return_unfitted_objects_without_test_outputs(self):
        for task, payload in self.supervised.items():
            with self.subTest(task=task):
                self.assertFalse(any(key.endswith("_test") for key in payload))
                with self.assertRaises(NotFittedError):
                    check_is_fitted(payload["preprocessor"])
                for partition in ["train", "validation"]:
                    x = payload["X_" + partition]
                    y = payload["y_" + partition]
                    audit = payload["audit_" + partition]
                    expected_ids = self.membership.loc[self.membership.Split.eq(partition), "RowId"]
                    self.assertEqual(x.index.tolist(), expected_ids.tolist())
                    self.assertTrue(x.index.equals(y.index))
                    self.assertTrue(x.index.equals(payload["groups_" + partition].index))
                    expected_groups = self.membership.set_index("RowId").loc[x.index, "DuplicateGroup"]
                    pd.testing.assert_series_equal(payload["groups_" + partition], expected_groups)
                    self.assertTrue(audit.included.all())
                    self.assertEqual(audit.source_row_id.tolist(), x.index.tolist())
                    expected_target = features.REGRESSION_TARGET if task == "regression" else features.CLASSIFICATION_TARGET
                    np.testing.assert_array_equal(y.to_numpy(), self.source.loc[x.index, expected_target].to_numpy())
                    self.assertNotIn(expected_target, x.columns)
        with self.assertRaises(NotFittedError):
            check_is_fitted(self.clustering["preprocessor"])

    def test_full_clustering_population_and_audit_agree(self):
        guest_columns = rules.CLUSTERING_GUEST_COLUMNS
        night_columns = rules.CLUSTERING_NIGHT_COLUMNS
        complete = self.source[guest_columns + night_columns].notna().all(axis=1)
        expected = (complete & self.source[guest_columns].sum(axis=1).ge(1)
                    & self.source[night_columns].sum(axis=1).ge(1))
        x, audit = self.clustering["X"], self.clustering["audit"]
        self.assertEqual(x.index.tolist(), self.source.index[expected].tolist())
        self.assertEqual(len(audit), len(self.source))
        self.assertEqual(int(audit.included.sum()), len(x))
        self.assertEqual(len(audit) - int((~audit.included).sum()), len(x))
        self.assertEqual(x.columns.tolist(), features.CLUSTERING_FEATURES)
        self.assertNotIn("ADR", x.columns)
        historical = load_clustering_data(include_adr=True)["X"]
        self.assertTrue(x.equals(historical.drop(columns="ADR")))
        self.assertNotIn("IsCanceled", x.columns)
        self.assertNotIn("ReservationStatus", x.columns)
        self.assertNotIn("ReservationStatusDate", x.columns)

    def test_saved_membership_rejects_ambiguous_or_crossed_assignments(self):
        small = pd.DataFrame({"RowId": [0, 1, 2], "DuplicateGroup": [0, 1, 2],
                              "Split": ["train", "validation", "test"]})
        _validate_membership(small, 3)
        crossed = small.copy()
        crossed.loc[1, "DuplicateGroup"] = 0
        with self.assertRaises(ValueError):
            _validate_membership(crossed, 3)
        repeated = small.copy()
        repeated.loc[1, "RowId"] = 0
        with self.assertRaises(ValueError):
            _validate_membership(repeated, 3)

    def test_source_signature_detects_changed_cells_and_row_order(self):
        original = "RowId,Value\n0,A\n1,B\n"
        reformatted = '"RowId","Value"\r\n0,A\r\n1,B\r\n'
        reordered = "RowId,Value\n1,B\n0,A\n"
        changed = "RowId,Value\n0,C\n1,B\n"
        expected = _csv_signature(io.StringIO(original, newline=""))
        self.assertEqual(expected, _csv_signature(io.StringIO(reformatted, newline="")))
        self.assertNotEqual(expected, _csv_signature(io.StringIO(reordered, newline="")))
        self.assertNotEqual(expected, _csv_signature(io.StringIO(changed, newline="")))

    def test_loader_refuses_a_source_version_mismatch(self):
        with patch("src.preprocessing.datasets._csv_signature", return_value="different"):
            with self.assertRaisesRegex(ValueError, "matching source/split pair"):
                load_supervised_data("regression")

    def test_complete_pipelines_fit_transform_without_row_or_target_changes(self):
        cases = [(task, payload["X_train"], payload["X_validation"], payload["preprocessor"])
                 for task, payload in self.supervised.items()]
        cases.append(("clustering", self.clustering["X"], self.clustering["X"].iloc[:5],
                      self.clustering["preprocessor"]))
        for task, x, later, fresh in cases:
            with self.subTest(task=task):
                original = x.copy(deep=True)
                preprocessor = clone(fresh)
                output = preprocessor.fit_transform(x)
                with warnings.catch_warnings(record=True):
                    warnings.simplefilter("always")
                    transformed = preprocessor.transform(later)
                self.assertEqual(output.shape[0], len(x))
                self.assertEqual(transformed.shape, (len(later), output.shape[1]))
                self.assertTrue(np.isfinite(output.data if sparse.issparse(output) else output).all())
                self.assertEqual(len(preprocessor.get_feature_names_out()), output.shape[1])
                pd.testing.assert_frame_equal(x, original)
                branches = dict(preprocessor.named_steps["features"].transformer_list)
                numeric = branches["numeric"]
                numeric_columns = numeric.get_feature_names_out().tolist()
                first_block = self.dense(output[:, :len(numeric_columns)])
                if task == "regression":
                    expected = x[numeric_columns].astype(float).fillna({"Children": x.Children.median()})
                    np.testing.assert_allclose(first_block, expected.to_numpy())
                else:
                    np.testing.assert_allclose(first_block.mean(axis=0), 0, atol=1e-10)
                category_block = output[:, len(numeric_columns):]
                self.assertTrue(set(np.unique(category_block.data if sparse.issparse(category_block)
                                              else category_block)) <= {0.0, 1.0})
                if task != "clustering":
                    encoder = branches["categorical"].named_transformers_["categorical"]
                    countries = encoder.categories_[features.REGRESSION_CATEGORICAL_FEATURES.index("Country")]
                    self.assertIn("Unknown", countries)
                    self.assertNotIn("NULL", countries)
                saved = io.BytesIO()
                joblib.dump(preprocessor, saved)
                saved.seek(0)
                restored = joblib.load(saved)
                np.testing.assert_array_equal(self.dense(restored.transform(x.iloc[:2])),
                                              self.dense(preprocessor.transform(x.iloc[:2])))

    def test_prediction_needs_no_target_and_uses_fitted_statistics(self):
        for task, payload in self.supervised.items():
            with self.subTest(task=task):
                x = payload["X_train"].iloc[:3].copy()
                x["Children"] = [0.0, np.nan, 2.0]
                x["LeadTime"] = [0.0, 10.0, 20.0]
                fitted = clone(payload["preprocessor"]).fit(x)
                numeric = dict(fitted.named_steps["features"].transformer_list)["numeric"]
                median = numeric.named_transformers_["Children"].named_steps["impute"].statistics_[0]
                self.assertEqual(median, 1)
                future = x.iloc[[0]].copy()
                future["Children"] = np.nan
                future["Country"] = "__UNSEEN_COUNTRY__"
                with warnings.catch_warnings(record=True):
                    warnings.simplefilter("always")
                    result = fitted.transform(future)
                self.assertEqual(result.shape[0], 1)
                self.assertEqual(numeric.named_transformers_["Children"].named_steps["impute"].statistics_[0], 1)
                if task == "classification":
                    self.assertEqual(numeric.named_transformers_["LeadTime"].named_steps["scale"].mean_[0], 10)
                future["Adults"] = np.nan
                with self.assertRaises(ValueError):
                    fitted.transform(future)


if __name__ == "__main__":
    unittest.main()
