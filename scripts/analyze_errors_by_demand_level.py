"""Analyze final test forecasting errors by actual demand level."""

from pathlib import Path

import numpy as np
import pandas as pd

INPUT_PATH = Path("reports/forecasting/final_test_predictions.csv")
OUTPUT_PATH = Path("reports/forecasting/final_test_by_demand_level.csv")

ACTUAL_COLUMN = "monthly_units_sold"
PREDICTION_COLUMN = "predicted_demand"

DEMAND_LABELS = [
    "Low demand",
    "Medium demand",
    "High demand",
    "Very high demand",
]


def main() -> None:
    """Calculate forecasting metrics across actual demand groups."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Prediction file not found: {INPUT_PATH}")

    data = pd.read_csv(INPUT_PATH)

    if data.empty:
        raise ValueError("Prediction dataset cannot be empty.")

    required_columns = [
        ACTUAL_COLUMN,
        PREDICTION_COLUMN,
    ]

    missing_columns = [
        column for column in required_columns if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    if not np.isfinite(data[[ACTUAL_COLUMN, PREDICTION_COLUMN]].to_numpy()).all():
        raise ValueError("Actual or predicted demand contains invalid values.")

    if (data[ACTUAL_COLUMN] < 0).any():
        raise ValueError("Actual demand cannot be negative.")

    data["absolute_error"] = (data[ACTUAL_COLUMN] - data[PREDICTION_COLUMN]).abs()

    data["error"] = data[PREDICTION_COLUMN] - data[ACTUAL_COLUMN]

    data["demand_level"] = pd.qcut(
        data[ACTUAL_COLUMN].rank(method="first"),
        q=4,
        labels=DEMAND_LABELS,
    )

    results = (
        data.groupby("demand_level", observed=True)
        .agg(
            test_rows=(ACTUAL_COLUMN, "size"),
            actual_demand=(ACTUAL_COLUMN, "sum"),
            predicted_demand=(PREDICTION_COLUMN, "sum"),
            absolute_error=("absolute_error", "sum"),
            total_error=("error", "sum"),
            MAE=("absolute_error", "mean"),
            RMSE=("error", lambda values: np.sqrt((values**2).mean())),
            average_actual_demand=(ACTUAL_COLUMN, "mean"),
        )
        .reset_index()
    )

    results["WAPE"] = np.where(
        results["actual_demand"] > 0,
        results["absolute_error"] / results["actual_demand"] * 100,
        np.nan,
    )

    results["bias_pct"] = np.where(
        results["actual_demand"] > 0,
        results["total_error"] / results["actual_demand"] * 100,
        np.nan,
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)

    print("\nFINAL TEST PERFORMANCE BY ACTUAL DEMAND LEVEL")
    print("=" * 100)

    print(
        results.to_string(
            index=False,
            float_format="%.2f",
        )
    )

    print(f"\nReport saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
