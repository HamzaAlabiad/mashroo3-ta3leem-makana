"""Run Milestone 2 ADR baselines, tuning and validation selection."""

from src.regression.train_milestone2 import run_validation_experiments


def main() -> None:
    result = run_validation_experiments()
    print("Milestone 2 regression validation experiments completed.")
    for row in result["comparison"]:
        print(
            f"{row['candidate']}: MAE={row['mae']:.4f}, "
            f"RMSE={row['rmse']:.4f}, R2={row['r2']:.6f}"
        )
    selected = result["selection"]
    print(f"Selected: {selected['model']} ({selected['variant']})")
    print("Final test evaluated: False")


if __name__ == "__main__":
    main()

