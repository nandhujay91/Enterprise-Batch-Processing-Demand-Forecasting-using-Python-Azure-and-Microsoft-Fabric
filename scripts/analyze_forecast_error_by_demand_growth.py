"""Analyze forecast errors by actual demand growth."""

import pandas as pd

HISTORY_PATH = "data/gold/forecasting_dataset.parquet"
PREDICTIONS_PATH = "reports/forecasting/final_test_predictions.csv"
OUTPUT_PATH = "reports/forecasting/final_test_by_demand_growth.csv"

HISTORY_START = pd.Timestamp("2011-06-01")
TEST_START = pd.Timestamp("2011-09-01")
TEST_END = pd.Timestamp("2011-12-01")
GROWTH_THRESHOLD = 0.20


def calculate_historical_demand(history: pd.DataFrame) -> pd.DataFrame:
    """Calculate average monthly demand before the test period."""

    historical = history.loc[
        (history["month_start"] >= HISTORY_START)
        & (history["month_start"] < TEST_START)
    ].copy()

    return (
        historical.groupby("product_key")
        .agg(
            historical_average_demand=("monthly_units_sold", "mean"),
            historical_months=("month_start", "nunique"),
        )
        .reset_index()
    )


def classify_demand_growth(data: pd.DataFrame) -> pd.DataFrame:
    """Classify products based on actual test-period demand growth."""

    result = data.copy()

    result["demand_growth_pct"] = (
        (result["actual_average_demand"] - result["historical_average_demand"])
        / result["historical_average_demand"].replace(0, float("nan"))
        * 100
    )

    conditions = [
        (
            (result["historical_average_demand"] == 0)
            & (result["actual_average_demand"] > 0)
        ),
        (
            (result["historical_average_demand"] == 0)
            & (result["actual_average_demand"] == 0)
        ),
        (result["demand_growth_pct"] < -GROWTH_THRESHOLD * 100),
        (result["demand_growth_pct"] > GROWTH_THRESHOLD * 100),
    ]

    labels = [
        "New demand",
        "No demand",
        "Strong decline",
        "Strong growth",
    ]

    result["demand_growth_segment"] = pd.Series(
        "Stable",
        index=result.index,
        dtype="object",
    )

    for condition, label in zip(conditions, labels, strict=True):
        result.loc[condition, "demand_growth_segment"] = label

    return result


def main() -> None:
    """Evaluate forecast errors across actual demand-growth segments."""

    history = pd.read_parquet(HISTORY_PATH)
    history["month_start"] = pd.to_datetime(history["month_start"])

    predictions = pd.read_csv(PREDICTIONS_PATH)
    predictions["month_start"] = pd.to_datetime(predictions["month_start"])

    predictions = predictions.loc[
        (predictions["month_start"] >= TEST_START)
        & (predictions["month_start"] < TEST_END)
    ].copy()

    historical_demand = calculate_historical_demand(history)

    test_summary = (
        predictions.groupby("product_key")
        .agg(
            actual_average_demand=("monthly_units_sold", "mean"),
            predicted_average_demand=("predicted_demand", "mean"),
            actual_demand=("monthly_units_sold", "sum"),
            predicted_demand=("predicted_demand", "sum"),
            absolute_error=(
                "monthly_units_sold",
                lambda values: 0.0,
            ),
        )
        .reset_index()
    )

    test_errors = predictions.copy()
    test_errors["error"] = (
        test_errors["predicted_demand"] - test_errors["monthly_units_sold"]
    )
    test_errors["absolute_error"] = test_errors["error"].abs()

    error_summary = (
        test_errors.groupby("product_key")
        .agg(
            absolute_error=("absolute_error", "sum"),
            total_error=("error", "sum"),
        )
        .reset_index()
    )

    product_results = historical_demand.merge(
        test_summary.drop(columns="absolute_error"),
        on="product_key",
        how="inner",
        validate="one_to_one",
    ).merge(
        error_summary,
        on="product_key",
        how="inner",
        validate="one_to_one",
    )

    product_results = classify_demand_growth(product_results)

    results = (
        product_results.groupby("demand_growth_segment")
        .agg(
            product_count=("product_key", "nunique"),
            actual_demand=("actual_demand", "sum"),
            predicted_demand=("predicted_demand", "sum"),
            absolute_error=("absolute_error", "sum"),
            total_error=("total_error", "sum"),
            average_historical_demand=("historical_average_demand", "mean"),
            average_actual_demand=("actual_average_demand", "mean"),
            average_predicted_demand=("predicted_average_demand", "mean"),
        )
        .reset_index()
    )

    results["WAPE"] = (
        results["absolute_error"]
        / results["actual_demand"].replace(0, float("nan"))
        * 100
    )

    results["bias_pct"] = (
        results["total_error"] / results["actual_demand"].replace(0, float("nan")) * 100
    )

    results = results.sort_values("demand_growth_segment")

    results.to_csv(OUTPUT_PATH, index=False)

    print("\nFINAL TEST PERFORMANCE BY ACTUAL DEMAND GROWTH")
    print("=" * 115)
    print(results.round(2).to_string(index=False))

    print(f"\nReport saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
