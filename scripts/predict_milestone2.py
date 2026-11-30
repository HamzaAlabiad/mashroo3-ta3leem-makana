"""Predict ADR with the saved Milestone 2 pipeline and show experiment results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.regression.artifact import load_json_records, load_regression_artifact, predict_frame


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT = PROJECT_ROOT / "outputs" / "artifacts" / "milestone2_final_pipeline.joblib"
VALIDATION_RESULTS = PROJECT_ROOT / "outputs" / "regression" / "milestone2_validation_results.json"
PCA_RESULTS = PROJECT_ROOT / "outputs" / "regression" / "milestone2_pca_results.json"
FINAL_RESULTS = PROJECT_ROOT / "outputs" / "regression" / "milestone2_final_results.json"


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def load_results_summary() -> dict:
    validation = _read_json(VALIDATION_RESULTS)
    pca = _read_json(PCA_RESULTS)
    final = _read_json(FINAL_RESULTS)
    return {
        "selection": final["selection"],
        "final_test_metrics": final["metrics"]["final_test"],
        "model_comparison": validation["comparison"],
        "tuning": {
            name: {
                "search_method": result["tuned"]["search_method"],
                "cv_best_mae": result["tuned"]["cv_best_mae"],
                "best_parameters": result["tuned"]["best_parameters"],
            }
            for name, result in validation["models"].items()
        },
        "pca_comparison": pca["comparison"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="JSON object or list of booking objects")
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument(
        "--show-results",
        action="store_true",
        help="Print validation, tuning, PCA and final-test summaries.",
    )
    args = parser.parse_args()
    if not args.input and not args.show_results:
        parser.error("provide --input, --show-results, or both")
    if args.show_results:
        print(json.dumps(load_results_summary(), indent=2))
    if args.input:
        payload = load_regression_artifact(args.artifact)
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

