"""Guard the E05 ADR boundary using its saved artifacts."""

import unittest

import joblib
import pandas as pd

from src.preprocessing.datasets import load_clustering_data
from src.preprocessing.features import CLUSTERING_NUMERIC_FEATURES, CLUSTERING_CATEGORICAL_FEATURES
from src.preprocessing.pipelines import make_segmentation_preprocessor
from src.preprocessing.policies import apply_category_replacements
from src.clustering.config import EXCLUDED_BOOKINGS, REMOVED_INPUTS
from src.clustering.config import ARTIFACTS_DIR, OUTPUT_DIR, REMOVED_FEATURES


class E05ArtifactTests(unittest.TestCase):
    def test_adr_is_descriptive_only(self):
        self.assertIn("ADR", REMOVED_FEATURES)
        inputs = load_clustering_data()["X"].drop(columns=REMOVED_INPUTS, index=EXCLUDED_BOOKINGS)
        self.assertEqual(inputs.shape, (78894, 11))
        numeric = [f for f in CLUSTERING_NUMERIC_FEATURES if f in inputs]
        categories = [f for f in CLUSTERING_CATEGORICAL_FEATURES if f in inputs]
        fresh = make_segmentation_preprocessor(numeric, categories)
        fresh.fit(apply_category_replacements(inputs))
        for algorithm, prefix in (("KMeans", "kmeans"), ("Agglomerative", "agglomerative"),
                                  ("DBSCAN", "dbscan")):
            with self.subTest(algorithm=algorithm):
                selected = pd.read_csv(OUTPUT_DIR / algorithm / "tuned" / "selected_features.csv")
                self.assertEqual(len(selected), 11)
                self.assertNotIn("ADR", selected["Feature"].tolist())
                filename = "clustering_preprocessor.joblib" if algorithm == "KMeans" else f"{prefix}_preprocessor.joblib"
                self.assertEqual(selected.Feature.tolist(), inputs.columns.tolist())
                path = ARTIFACTS_DIR / filename
                preprocessor = joblib.load(path) if path.exists() else fresh
                self.assertEqual(list(preprocessor.feature_names_in_), inputs.columns.tolist())
                self.assertNotIn("ADR", preprocessor.feature_names_in_)
                self.assertTrue(all("ADR" not in name for name in preprocessor.get_feature_names_out()))
                profile = pd.read_csv(OUTPUT_DIR / algorithm / "analysis" / "cluster_profiles.csv")
                self.assertIn("ADR", profile.columns)


if __name__ == "__main__":
    unittest.main()
