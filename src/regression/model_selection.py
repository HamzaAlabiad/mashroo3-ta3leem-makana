"""Rank ADR candidates on validation data and rebuild the frozen winner."""

from .constants import BASELINE_PARAMETERS
from .modeling import make_milestone2_pipeline, make_pca_pipeline


def validation_rank(metrics: dict) -> tuple[float, float, float]:
    """Minimize MAE, then RMSE, then prefer a higher R²."""
    return metrics["mae"], metrics["rmse"], -metrics["r2"]


def select_validation_candidate(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("At least one validation candidate is required.")
    required = {"model", "variant", "mae", "rmse", "r2", "parameters"}
    if any(not required.issubset(row) for row in rows):
        raise ValueError("A validation candidate is incomplete.")
    winner = min(rows, key=validation_rank)
    return {
        "criterion": "lowest validation MAE; RMSE then R² break exact ties",
        "model": winner["model"],
        "variant": winner["variant"],
        "parameters": winner["parameters"],
        "validation_metrics": {
            metric: winner[metric] for metric in ["mae", "mse", "rmse", "r2"]
        },
    }


def freeze_selection(validation: dict, pca: dict) -> dict:
    """Compare the validation winner with eligible PCA rows before final testing."""
    if validation["experiment"]["final_test_evaluated"] or pca["experiment"]["final_test_evaluated"]:
        raise AssertionError("Selection evidence must not contain final-test results.")
    selection = dict(validation["selection"])
    pca_candidates = [row for row in pca["comparison"] if row["variant"] == "pca"]
    if pca_candidates:
        best_pca = min(pca_candidates, key=validation_rank)
        if validation_rank(best_pca) < validation_rank(selection["validation_metrics"]):
            selection = {
                "criterion": "lowest validation MAE across tuned/baseline and PCA candidates",
                "model": best_pca["model"],
                "variant": "pca",
                "parameters": BASELINE_PARAMETERS[best_pca["model"]],
                "validation_metrics": {
                    metric: best_pca[metric] for metric in ["mae", "mse", "rmse", "r2"]
                },
            }
    selection["frozen_before_test"] = True
    return selection


def build_selected_model(selection: dict, preprocessor):
    if selection["variant"] == "pca":
        return make_pca_pipeline(
            selection["model"], preprocessor, selection["parameters"],
        )
    return make_milestone2_pipeline(
        selection["model"], preprocessor, selection["parameters"],
    )
