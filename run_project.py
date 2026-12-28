import argparse

from src import config
from src.train import run_training


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate the Project 2 exoplanet classifier."
    )
    parser.add_argument(
        "--database",
        type=str,
        default=str(config.DATABASE_PATH),
        help="Path to the Project 1 SQLite database.",
    )
    arguments = parser.parse_args()

    results = run_training(arguments.database)
    test_metrics = results["held_out_test"]["tuned_model"]

    print("\nProject 2 training complete")
    print(f"Dataset rows: {results['dataset']['records']}")
    print(f"Best model: {results['model_selection']['best_model']}")
    print(f"Cross-validation F1: {results['model_selection']['best_cv_f1']:.3f}")
    print("Held-out test metrics:")
    for name, value in test_metrics.items():
        print(f"  {name}: {value:.3f}")
    print(f"\nModel saved to: {config.BEST_MODEL_PATH}")
    print(f"Results saved to: {config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
