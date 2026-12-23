"""Analyze final test forecast errors by historical demand trend."""

import pandas as pd

HISTORY_PATH = "data/gold/forecasting_dataset.parquet"
PREDICTIONS_PATH = "reports/forecasting/final_test_predictions.csv"
OUTPUT_PATH = "reports/forecasting/final_test_by_historical_trend.csv"

HISTORY_START = pd.Timestamp("2011-03-01")
TEST_START = pd.Timestamp("2011-09-01")
TEST_END = pd.Timestamp("2011-12-01")
TREND_THRESHOLD = 0.20


def classify_historical_trend(history: pd.DataFrame) -> pd.DataFrame:
    """Classify products using six months of pre-test demand."""

    historical = history.loc[
        (history["month_start"] >= HISTORY_START)
        & (history["month_start"] < TEST_START)
    ].copy()

    historical = historical.sort_values(["product_key", "month_start"])

    records = []

    for product_key, group in historical.groupby("product_key"):
        if len(group) != 6:
            continue

        demand = group["monthly_units_sold"].to_numpy()

        previous_average = float(demand[:3].mean())
        recent_average = float(demand[3:].mean())

        if previous_average == 0 and recent_average > 0:
            trend = "New demand"
        elif previous_average == 0 and recent_average == 0:
            trend = "No demand"
        else:
            change_pct = (recent_average - previous_average) / previous_average

            if change_pct > TREND_THRESHOLD:
                trend = "Rising"
            elif change_pct < -TREND_THRESHOLD:
                trend = "Falling"
            else:
                trend = "Stable"

        records.append(
            {
                "product_key": product_key,
                "previous_3m_average": previous_average,
                "recent_3m_average": recent_average,
                "historical_trend": trend,
            }
        )

    return pd.DataFrame(records)


def main() -> None:
    """Generate forecasting error analysis by historical trend."""

    history = pd.read_parquet(HISTORY_PATH)
    history["month_start"] = pd.to_datetime(history["month_start"])

    predictions = pd.read_csv(PREDICTIONS_PATH)
    predictions["month_start"] = pd.to_datetime(predictions["month_start"])

    predictions = predictions.loc[
        (predictions["month_start"] >= TEST_START)
        & (predictions["month_start"] < TEST_END)
    ].copy()

    trend_data = classify_historical_trend(history)

    evaluation = predictions.merge(
        trend_data,
        on="product_key",
        how="inner",
        validate="many_to_one",
    )

    evaluation["error"] = (
        evaluation["predicted_demand"] - evaluation["monthly_units_sold"]
    )
    evaluation["absolute_error"] = evaluation["error"].abs()

    results = (
        evaluation.groupby("historical_trend")
        .agg(
            product_count=("product_key", "nunique"),
            test_rows=("product_key", "size"),
            actual_demand=("monthly_units_sold", "sum"),
            predicted_demand=("predicted_demand", "sum"),
            absolute_error=("absolute_error", "sum"),
            total_error=("error", "sum"),
            MAE=("absolute_error", "mean"),
            RMSE=("error", lambda values: (values.pow(2).mean()) ** 0.5),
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

    results = results.sort_values("historical_trend")

    results.to_csv(OUTPUT_PATH, index=False)

    print("\nFINAL TEST PERFORMANCE BY HISTORICAL DEMAND TREND")
    print("=" * 110)
    print(results.round(2).to_string(index=False))

    print(f"\nReport saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
