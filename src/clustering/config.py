from pathlib import Path

EXPERIMENT_NAME = "E04_reduced_12_features"

REMOVED_FEATURES = [
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "PreviousCancellations",
    "BookingChanges",
    "DistributionChannel",
]

EXCLUDED_BOOKINGS = [8455]

K_VALUES = range(2, 15)
RANDOM_STATE = 42
N_INIT = 10
SAMPLE_SIZE = 5000

NUMERIC_THRESHOLD = 0.15
CATEGORICAL_THRESHOLD = 10

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "clustering" / EXPERIMENT_NAME

TUNED_DIR = OUTPUT_DIR / "tuned"
ANALYSIS_DIR = OUTPUT_DIR / "analysis"