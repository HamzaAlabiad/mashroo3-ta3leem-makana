from pathlib import Path

# Name the feature set so its outputs stay separate from other experiments.
EXPERIMENT_NAME = "E05_reduced_11_features"

# These six columns are omitted from the reduced 11-feature experiment.
REMOVED_INPUTS = [
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "PreviousCancellations",
    "BookingChanges",
    "DistributionChannel",
]
REMOVED_FEATURES = REMOVED_INPUTS + ["ADR"]

# Exclude this booking row consistently across the clustering scripts.
EXCLUDED_BOOKINGS = [8455]

# Try these cluster counts; the fixed seed and repeated starts make comparisons reproducible.
K_VALUES = range(2, 15)
RANDOM_STATE = 42
N_INIT = 10
SAMPLE_SIZE = 5000

# Profile thresholds flag weak feature separation for later review.
NUMERIC_THRESHOLD = 0.15
CATEGORICAL_THRESHOLD = 10

# Resolve paths from this file so scripts work from different working directories.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "clustering" / EXPERIMENT_NAME
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "clustering" / EXPERIMENT_NAME

TUNED_DIR = OUTPUT_DIR / "KMeans" / "tuned"
ANALYSIS_DIR = OUTPUT_DIR / "KMeans" / "analysis"
# Choose which saved model, experiment, and stage to describe in reports.
PROFILE_ALGORITHM = "agglomerative"
PROFILE_EXPERIMENT = EXPERIMENT_NAME
PROFILE_STAGE = "tuned"
