"""Guard the E05 ADR boundary using its saved artifacts."""

import unittest

import joblib
import pandas as pd

from src.clustering.config import ARTIFACTS_DIR, OUTPUT_DIR, REMOVED_FEATURES


class E05ArtifactTests(unittest.TestCase):
    def test_adr_is_descriptive_only(self):
        self.assertIn("ADR", REMOVED_FEATURES)
        for algorithm, prefix in (("KMeans", "kmeans"), ("Agglomerative", "agglomerative"),
                                  ("DBSCAN", "dbscan")):
            with self.subTest(algorithm=algorithm):
                selected = pd.read_csv(OUTPUT_DIR / algorithm / "tuned" / "selected_features.csv")
                self.assertEqual(len(selected), 11)
                self.assertNotIn("ADR", selected["Feature"].tolist())
                filename = "clustering_preprocessor.joblib" if algorithm == "KMeans" else f"{prefix}_preprocessor.joblib"
                preprocessor = joblib.load(ARTIFACTS_DIR / filename)
                self.assertNotIn("ADR", preprocessor.feature_names_in_)
                self.assertTrue(all("ADR" not in name for name in preprocessor.get_feature_names_out()))
                profile = pd.read_csv(OUTPUT_DIR / algorithm / "analysis" / "cluster_profiles.csv")
                self.assertIn("ADR", profile.columns)


if __name__ == "__main__":
    unittest.main()
