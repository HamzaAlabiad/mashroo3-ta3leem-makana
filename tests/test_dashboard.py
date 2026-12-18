import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.gui.pages.clustering import SEGMENTS, points
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.classification.cli import example_path, artifact_path
from src.classification.predict import prepare_booking, predict_booking, load_classifier
from src.gui import results, inference
from src.gui.pages.prediction import GROUPS
from src.preprocessing.datasets import load_clustering_data
from src.preprocessing.features import (
    CLASSIFICATION_FEATURES, REGRESSION_FEATURES, HISTORICAL_NUMERIC_FEATURES,
    CLUSTERING_CATEGORICAL_FEATURES,
)
from src.preprocessing.pipelines import make_segmentation_preprocessor
from src.preprocessing.policies import apply_category_replacements
from src.regression.artifact import load_regression_artifact, predict_frame


class DashboardTests(unittest.TestCase):
    def test_shared_inputs(self):
        fields = [field for group in GROUPS.values() for field in group]
        self.assertCountEqual(fields, CLASSIFICATION_FEATURES)
        self.assertCountEqual(fields, REGRESSION_FEATURES)
        self.assertFalse({"ADR", "IsCanceled", "RowId", "Split", "DuplicateGroup"} & set(fields))

    def test_study_features_and_distances(self):
        study = load_clustering_data(include_adr=True)["X"]
        default = load_clustering_data()["X"]
        self.assertTrue(default.equals(study.drop(columns="ADR")))
        self.assertNotIn("IsCanceled", study)
        fields = pd.read_csv(results.study_folder("E05", "K-Means") / "tuned/selected_features.csv").Feature.tolist()
        x = apply_category_replacements(default.drop(index=8455)[fields])
        self.assertEqual(x.shape, (78894, 11))
        self.assertEqual(set(x.index), set(points("E05", "K-Means").RowId))
        numeric = [c for c in HISTORICAL_NUMERIC_FEATURES if c in x]
        categorical = [c for c in CLUSTERING_CATEGORICAL_FEATURES if c in x]
        original = ColumnTransformer([
            ("numeric", StandardScaler(), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ])
        shared = make_segmentation_preprocessor(numeric, categorical)
        self.assertEqual((original.fit_transform(x) != shared.fit_transform(x)).nnz, 0)

    def test_results(self):
        for split, size in [("validation", 11966), ("test", 12065)]:
            frame = results.classification(split)
            self.assertEqual(frame.Candidate.nunique(), 11)
            for row in frame.itertuples():
                self.assertEqual(np.sum(json.loads(row.confusion_matrix)), size)

    def test_segment_studies(self):
        for study, k, noise in [("E05", 4, 54), ("E04", 3, 64)]:
            scores = results.comparison(study).set_index("Algorithm")
            self.assertTrue(scores.Bookings.eq(5000 - noise).all())
            self.assertEqual(scores.loc["K-Means", "Clusters"], k)
            for name, trials in [("K-Means", 13), ("Agglomerative", 42), ("DBSCAN", 40)]:
                folder = results.study_folder(study, name)
                fields = pd.read_csv(folder / "tuned/selected_features.csv").Feature.tolist()
                self.assertEqual("ADR" in fields, study == "E04")
                self.assertNotIn("IsCanceled", fields)
                self.assertEqual(len(fields), 11 if study == "E05" else 12)
                rows = results.cluster_trials(study, name)
                self.assertEqual(len(rows), trials)
                flag = "BestSilhouette" if name == "K-Means" else "SelectedConfiguration"
                selected = rows[rows[flag]]
                self.assertEqual(len(selected), 1)
                if name == "K-Means":
                    self.assertEqual(selected.K.item(), k)
                    self.assertEqual(selected.Silhouette.item(), rows.Silhouette.max())
                if name == "Agglomerative":
                    self.assertTrue((folder / "tuned/agglomerative_dendrogram.png").is_file())
                frame = points(study, name)
                self.assertEqual(frame.RowId.nunique(), 78894 if name == "K-Means" else 5000)
                self.assertFalse(frame.Group.isna().any())
                self.assertEqual(frame.Cluster.eq(-1).sum(), noise if name == "DBSCAN" else 0)
                groups = SEGMENTS[study][name]
                self.assertEqual(len(groups), scores.loc[name, "Clusters"])
                profiles = pd.read_csv(folder / "analysis/cluster_profiles.csv", nrows=len(groups))
                self.assertEqual(profiles.Bookings.tolist(), [frame.Group.eq(g).sum() for g in groups])
                self.assertTrue(profiles.ADR.notna().all())

    def test_missing_and_invalid_inputs(self):
        with self.assertRaisesRegex(FileNotFoundError, "rebuild"):
            inference.artifact_stamp(Path("missing-demo.joblib"), "rebuild")
        booking = json.loads(example_path(1).read_text())
        with self.assertRaises(ValueError):
            inference.predict(dict(booking, Adults=-2))
        with self.assertRaises(ValueError):
            inference.predict(dict(booking, IsCanceled=1))

    @unittest.skipUnless(artifact_path("catboost_tuned").exists() and inference.ARTIFACT_PATH.exists(),
                         "Build local GUI pipelines for live parity checks")
    def test_all_examples_match_model_interfaces(self):
        cat = load_classifier(artifact_path("catboost_tuned"))
        forest = load_regression_artifact(inference.ARTIFACT_PATH)
        for i in range(1, 21):
            with self.subTest(example=i):
                booking = json.loads(example_path(i).read_text())
                form_values = inference.form_defaults(booking)
                self.assertCountEqual(form_values, CLASSIFICATION_FEATURES)
                prediction = inference.predict(form_values)
                self.assertAlmostEqual(prediction.pop("ADR"), predict_frame(forest, prepare_booking(booking))[0])
                self.assertEqual(prediction, predict_booking(booking, cat))
        booking.update(Country="UNKNOWN_CODE", Children=None, Company=None)
        self.assertTrue(np.isfinite(inference.predict(booking)["ADR"]))


class RevenueDeskTests(unittest.TestCase):
    def test_reporting_periods(self):
        from src.gui.history import bookings, periods, summary
        records = bookings()
        current, previous = periods(records, "Mar – Aug 2017", "Direct")
        self.assertTrue(current.Channel.eq("Direct").all())
        self.assertTrue(previous.Channel.eq("Direct").all())
        self.assertEqual(current.Month.min().month, 3)
        self.assertEqual(previous.Month.max().month, 2)
        self.assertTrue(current.index.intersection(previous.index).empty)
        self.assertAlmostEqual(summary(current)[2], current.IsCanceled.sum()/len(current))
        full, earlier = periods(records, "All available dates", "All channels")
        self.assertEqual(len(full), 55299)
        self.assertTrue(earlier.empty)

    def test_business_labels(self):
        from src.gui.labels import label, short_settings
        self.assertTrue(all("_" not in label(field) for field in CLASSIFICATION_FEATURES))
        records = results.read_json(results.CLASSIFICATION / "records.json")
        for stages in records["searches"].values():
            for stage in stages:
                for trial in stage["trials"]:
                    text = short_settings(trial["parameters"])
                    self.assertNotIn("_", text)
                    self.assertNotIn("{", text)
