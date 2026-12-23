"""Analyze final test forecasting performance by month."""

from pathlib import Path

import numpy as np
import pandas as pd

INPUT_PATH = Path("reports/forecasting/final_test_predictions.csv")
OUTPUT_PATH = Path("reports/forecasting/final_test_monthly_metrics.csv")

ACTUAL_COLUMN = "monthly_units_sold"
PREDICTION_COLUMN = "predicted_demand"


def main() -> None:
    """Calculate monthly demand, errors, and forecast bias."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Prediction file not found: {INPUT_PATH}")

    data = pd.read_csv(INPUT_PATH)

    required_columns = [
        "month_start",
        ACTUAL_COLUMN,
        PREDICTION_COLUMN,
    ]

    missing_columns = [
        column for column in required_columns if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    if data.empty:
        raise ValueError("Prediction dataset is empty.")

    data["month_start"] = pd.to_datetime(
        data["month_start"],
        errors="raise",
    )

    if not np.isfinite(data[[ACTUAL_COLUMN, PREDICTION_COLUMN]].to_numpy()).all():
        raise ValueError("Actual or predicted demand contains invalid values.")

    data["error"] = data[PREDICTION_COLUMN] - data[ACTUAL_COLUMN]
    data["absolute_error"] = data["error"].abs()
    data["squared_error"] = data["error"] ** 2

    monthly = (
        data.groupby("month_start")
        .agg(
            product_count=("product_key", "nunique"),
            test_rows=(ACTUAL_COLUMN, "size"),
            actual_demand=(ACTUAL_COLUMN, "sum"),
            predicted_demand=(PREDICTION_COLUMN, "sum"),
            absolute_error=("absolute_error", "sum"),
            squared_error=("squared_error", "sum"),
            total_error=("error", "sum"),
        )
        .reset_index()
    )

    monthly["MAE"] = monthly["absolute_error"] / monthly["test_rows"]
    monthly["RMSE"] = np.sqrt(monthly["squared_error"] / monthly["test_rows"])

    monthly["WAPE"] = np.where(
        monthly["actual_demand"] > 0,
        monthly["absolute_error"] / monthly["actual_demand"] * 100,
        np.nan,
    )

    monthly["bias_pct"] = np.where(
        monthly["actual_demand"] > 0,
        monthly["total_error"] / monthly["actual_demand"] * 100,
        np.nan,
    )

    monthly["demand_difference"] = (
        monthly["predicted_demand"] - monthly["actual_demand"]
    )

    monthly = monthly.sort_values("month_start")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(OUTPUT_PATH, index=False)

    print("\nMONTHLY FINAL TEST FORECAST PERFORMANCE")
    print("=" * 90)

    print(
        monthly[
            [
                "month_start",
                "product_count",
                "actual_demand",
                "predicted_demand",
                "MAE",
                "RMSE",
                "WAPE",
                "bias_pct",
            ]
        ].to_string(
            index=False,
            float_format="%.2f",
        )
    )

    print(f"\nMonthly report saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
