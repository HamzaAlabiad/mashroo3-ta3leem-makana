"""Run the single authorized final-test evaluation for ADR regression."""

import argparse

from src.regression.finalize_milestone2 import run_final_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--confirm-final-test",
        action="store_true",
        help="Confirm that model selection is frozen and evaluate the held-out test once.",
    )
    args = parser.parse_args()
    result = run_final_evaluation(confirm_final_test=args.confirm_final_test)
    selected = result["selection"]
    metrics = result["metrics"]["final_test"]
    print(f"Final model: {selected['model']} ({selected['variant']})")
    print(
        f"Final test: MAE={metrics['mae']:.4f}, MSE={metrics['mse']:.4f}, "
        f"RMSE={metrics['rmse']:.4f}, R2={metrics['r2']:.6f}"
    )
    print("Final test evaluation count: 1")


if __name__ == "__main__":
    main()

