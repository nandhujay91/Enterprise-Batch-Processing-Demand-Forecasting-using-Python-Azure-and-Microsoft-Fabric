"""Analyze final test forecast bias and largest error contributors."""

from pathlib import Path

import numpy as np
import pandas as pd

PREDICTIONS_PATH = Path("reports/forecasting/final_test_predictions.csv")
REPORT_DIR = Path("reports/forecasting")

TARGET_COLUMN = "monthly_units_sold"
PREDICTION_COLUMN = "predicted_demand"


def main() -> None:
    """Analyze prediction bias and product-level test errors."""

    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(f"Prediction report not found: {PREDICTIONS_PATH}")

    data = pd.read_csv(PREDICTIONS_PATH)

    if data.empty:
        raise ValueError("Test prediction dataset is empty.")

    required_columns = [
        "product_key",
        TARGET_COLUMN,
        PREDICTION_COLUMN,
    ]

    missing_columns = [
        column for column in required_columns if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    if not np.isfinite(data[[TARGET_COLUMN, PREDICTION_COLUMN]].to_numpy()).all():
        raise ValueError("Actual or predicted demand contains invalid values.")

    data["error"] = data[PREDICTION_COLUMN] - data[TARGET_COLUMN]
    data["absolute_error"] = data["error"].abs()

    actual_total = data[TARGET_COLUMN].sum()
    predicted_total = data[PREDICTION_COLUMN].sum()
    absolute_error_total = data["absolute_error"].sum()

    overall_wape = (
        absolute_error_total / actual_total * 100 if actual_total > 0 else np.nan
    )

    overall_bias = (
        (predicted_total - actual_total) / actual_total * 100
        if actual_total > 0
        else np.nan
    )

    product_errors = (
        data.groupby("product_key")
        .agg(
            actual_demand=(TARGET_COLUMN, "sum"),
            predicted_demand=(PREDICTION_COLUMN, "sum"),
            total_absolute_error=("absolute_error", "sum"),
            mean_absolute_error=("absolute_error", "mean"),
            total_error=("error", "sum"),
        )
        .reset_index()
    )

    product_errors["product_wape"] = np.where(
        product_errors["actual_demand"] > 0,
        (product_errors["total_absolute_error"] / product_errors["actual_demand"])
        * 100,
        np.nan,
    )

    product_errors["bias_pct"] = np.where(
        product_errors["actual_demand"] > 0,
        (product_errors["total_error"] / product_errors["actual_demand"]) * 100,
        np.nan,
    )

    product_errors = product_errors.sort_values(
        "total_absolute_error",
        ascending=False,
    )

    product_errors["error_contribution_pct"] = (
        product_errors["total_absolute_error"] / absolute_error_total * 100
    )

    top_10_contribution = product_errors.head(10)["error_contribution_pct"].sum()

    underforecast_products = (product_errors["total_error"] < 0).sum()

    overforecast_products = (product_errors["total_error"] > 0).sum()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = REPORT_DIR / "final_test_product_errors.csv"

    product_errors.to_csv(output_path, index=False)

    print("\nFINAL TEST BIAS ANALYSIS")
    print("=" * 65)

    print(f"Actual demand: {actual_total:,.2f}")
    print(f"Predicted demand: {predicted_total:,.2f}")
    print(f"Total absolute error: {absolute_error_total:,.2f}")
    print(f"Overall WAPE: {overall_wape:.2f}%")
    print(f"Overall bias: {overall_bias:.2f}%")

    print("\nPRODUCT BIAS DISTRIBUTION")
    print(f"Underforecast products: {underforecast_products}")
    print(f"Overforecast products: {overforecast_products}")

    print("\nTOP 10 ERROR CONTRIBUTORS")
    print(
        product_errors.head(10)[
            [
                "product_key",
                "actual_demand",
                "predicted_demand",
                "total_absolute_error",
                "error_contribution_pct",
            ]
        ].to_string(
            index=False,
            float_format="%.2f",
        )
    )

    print(f"\nTop 10 products' contribution to total error: {top_10_contribution:.2f}%")

    print(f"\nProduct error report saved to: {output_path}")


if __name__ == "__main__":
    main()
