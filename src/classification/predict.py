"""Load the saved classifier and predict cancellation for one raw booking."""

import argparse
import json
import math
from pathlib import Path

import joblib
import pandas as pd

from src.preprocessing.features import (
    CLASSIFICATION_CATEGORICAL_FEATURES,
    CLASSIFICATION_FEATURES,
    CLASSIFICATION_NUMERIC_FEATURES,
)


ARTIFACT = (
    Path(__file__).resolve().parents[2] / "artifacts" / "classification" / "selected_pipeline_five_fold.joblib"
)


def load_classifier(path=ARTIFACT):
    # Only load an artifact generated locally by the project training command.
    if not Path(path).is_file():
        raise FileNotFoundError("Build the classification artifact before running inference.")
    return joblib.load(path)


def prepare_booking(booking):
    if not isinstance(booking, dict):
        raise ValueError("Expected one booking as a JSON object.")
    unknown = set(booking) - set(CLASSIFICATION_FEATURES)
    if unknown:
        raise ValueError("Unexpected fields: " + ", ".join(sorted(unknown)))

    fields = booking.copy()
    fields.setdefault("Children", None)
    for name in ["Country", "Agent", "Company"]:
        if fields.get(name) is None:
            fields[name] = "NULL"

    missing = set(CLASSIFICATION_FEATURES) - set(fields)
    if missing:
        raise ValueError("Missing fields: " + ", ".join(sorted(missing)))

    for name in CLASSIFICATION_NUMERIC_FEATURES:
        value = fields[name]
        if name == "Children" and value is None:
            fields[name] = float("nan")
        elif type(value) not in (int, float) or not math.isfinite(value) or value < 0 or value % 1:
            raise ValueError(f"{name} must be a nonnegative whole number.")

    for name in CLASSIFICATION_CATEGORICAL_FEATURES:
        value = fields[name]
        if name == "IsRepeatedGuest":
            if type(value) is not int or value not in (0, 1):
                raise ValueError("IsRepeatedGuest must be 0 or 1.")
        elif not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonempty string.")
        else:
            fields[name] = value.strip()
    return pd.DataFrame([fields], columns=CLASSIFICATION_FEATURES)


def predict_booking(booking, artifact):
    x = prepare_booking(booking)
    pipeline = artifact["pipeline"]
    if list(pipeline.classes_) != [0, 1]:
        raise ValueError("Expected labels [0, 1].")
    probability = float(pipeline.predict_proba(x)[0, 1])
    prediction = int(probability > artifact.get("threshold", 0.5))
    return {
        "model": artifact["selected_candidate"],
        "IsCanceled": prediction,
        "cancellation_probability": probability,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="JSON file for one booking")
    args = parser.parse_args()
    try:
        booking = json.loads(args.input.read_text(encoding="utf-8-sig"))
        print(json.dumps(predict_booking(booking, load_classifier()), indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
