"""Run Ridge and Random Forest validation comparisons with and without PCA."""

from src.regression.pca_experiments import run_pca_experiments


def main() -> None:
    result = run_pca_experiments()
    print("Milestone 2 regression PCA comparisons completed.")
    for row in result["comparison"]:
        print(
            f"{row['candidate']}: MAE={row['mae']:.4f}, "
            f"RMSE={row['rmse']:.4f}, R2={row['r2']:.6f}"
        )
    print("Final test evaluated: False")


if __name__ == "__main__":
    main()

