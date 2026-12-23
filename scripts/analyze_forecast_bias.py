"""Analyze overall and monthly demand forecasting bias."""

from pathlib import Path

import pandas as pd

DATA_PATH = Path("reports/forecasting/product_level_forecasting_errors.csv")

OUTPUT_PATH = Path("reports/forecasting/forecast_bias_analysis.csv")


def main() -> None:
    """Calculate aggregate forecasting bias."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Product error report not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)

    required_columns = [
        "actual_demand",
        "predicted_demand",
        "total_absolute_error",
        "bias",
    ]

    missing_columns = set(required_columns).difference(data.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    total_actual = data["actual_demand"].sum()
    total_predicted = data["predicted_demand"].sum()

    total_absolute_error = data["total_absolute_error"].sum()

    overall_wape = (
        total_absolute_error / total_actual * 100 if total_actual > 0 else float("nan")
    )

    overall_bias = (
        (total_predicted - total_actual) / total_actual * 100
        if total_actual > 0
        else float("nan")
    )

    underforecast_products = (data["bias"] < 0).sum()
    overforecast_products = (data["bias"] > 0).sum()
    balanced_products = (data["bias"] == 0).sum()

    print("\nOVERALL FORECASTING BIAS")
    print("=" * 55)

    print(f"Products analyzed:       {len(data):,}")
    print(f"Actual demand:           {total_actual:,.2f}")
    print(f"Predicted demand:        {total_predicted:,.2f}")
    print(f"Total demand difference: {total_predicted - total_actual:,.2f}")
    print(f"Overall WAPE:            {overall_wape:.2f}%")
    print(f"Overall bias:            {overall_bias:.2f}%")

    print("\nPRODUCT BIAS DISTRIBUTION")
    print("=" * 55)

    print(f"Underforecast products: {underforecast_products:,}")
    print(f"Overforecast products:  {overforecast_products:,}")
    print(f"Balanced products:      {balanced_products:,}")

    summary = pd.DataFrame(
        [
            {
                "products_analyzed": len(data),
                "actual_demand": total_actual,
                "predicted_demand": total_predicted,
                "overall_wape": overall_wape,
                "overall_bias": overall_bias,
                "underforecast_products": underforecast_products,
                "overforecast_products": overforecast_products,
                "balanced_products": balanced_products,
            }
        ]
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT_PATH, index=False)

    print(f"\nReport saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
