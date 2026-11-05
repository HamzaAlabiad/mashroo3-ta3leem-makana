"""Command-line entry point for the real H2 Milestone 1 experiment."""

from src.regression.train_milestone1 import run_experiment


def main() -> None:
    result = run_experiment()
    print("Milestone 1 OLS baseline completed.")
    print(f"Train rows: {result['split']['train_rows']:,}")
    print(f"Validation rows: {result['split']['validation_rows']:,}")
    for partition in ["train", "validation"]:
        metrics = result["metrics"]["ols"][partition]
        print(
            f"OLS {partition}: MAE={metrics['mae']:.4f}, "
            f"MSE={metrics['mse']:.4f}, RMSE={metrics['rmse']:.4f}, "
            f"R2={metrics['r2']:.6f}"
        )
    print("Final test evaluated: False")


if __name__ == "__main__":
    main()
