"""Run inference with the saved Milestone 1 baseline artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.regression.artifact import load_baseline_artifact, load_json_records, predict_frame


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT = PROJECT_ROOT / "outputs" / "artifacts" / "milestone1_ols_pipeline.joblib"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="JSON object or list of booking objects")
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    args = parser.parse_args()
    payload = load_baseline_artifact(args.artifact)
    data = load_json_records(args.input)
    predictions = predict_frame(payload, data)
    print(json.dumps({
        "model_label": payload["model_label"],
        "prediction_point": payload["prediction_point"],
        "target": payload["target"],
        "predictions": predictions.tolist(),
    }, indent=2))


if __name__ == "__main__":
    main()
