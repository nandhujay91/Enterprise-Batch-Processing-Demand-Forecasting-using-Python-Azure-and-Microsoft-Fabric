"""Analyze monthly test forecast bias by historical demand momentum."""

from pathlib import Path

import numpy as np
import pandas as pd

HISTORY_PATH = Path("data/gold/forecasting_dataset.parquet")
PREDICTIONS_PATH = Path("reports/forecasting/final_test_predictions.csv")
OUTPUT_PATH = Path("reports/forecasting/monthly_bias_by_historical_momentum.csv")

EARLIER_START = pd.Timestamp("2011-03-01")
EARLIER_END = pd.Timestamp("2011-06-01")
RECENT_START = pd.Timestamp("2011-06-01")
RECENT_END = pd.Timestamp("2011-09-01")
MOMENTUM_THRESHOLD = 20.0


def calculate_momentum(history: pd.DataFrame) -> pd.DataFrame:
    """Calculate momentum using historical data before the test period."""

    historical = history.loc[
        (history["month_start"] >= EARLIER_START)
        & (history["month_start"] < RECENT_END)
    ].copy()

    earlier = (
        historical.loc[historical["month_start"] < EARLIER_END]
        .groupby("product_key")["monthly_units_sold"]
        .mean()
        .rename("earlier_average_demand")
    )

    recent = (
        historical.loc[historical["month_start"] >= RECENT_START]
        .groupby("product_key")["monthly_units_sold"]
        .mean()
        .rename("recent_average_demand")
    )

    result = pd.concat([earlier, recent], axis=1).reset_index()

    result["momentum_pct"] = (
        (result["recent_average_demand"] - result["earlier_average_demand"])
        / result["earlier_average_demand"].replace(0, np.nan)
        * 100
    )

    conditions = [
        (result["earlier_average_demand"] == 0) & (result["recent_average_demand"] > 0),
        (result["earlier_average_demand"] == 0)
        & (result["recent_average_demand"] == 0),
        result["momentum_pct"] < -MOMENTUM_THRESHOLD,
        result["momentum_pct"] > MOMENTUM_THRESHOLD,
    ]

    labels = [
        "Emerging demand",
        "No historical demand",
        "Declining demand",
        "Growing demand",
    ]

    result["momentum_segment"] = "Stable demand"

    for condition, label in zip(conditions, labels, strict=True):
        result.loc[condition, "momentum_segment"] = label

    return result[["product_key", "momentum_segment"]]


def main() -> None:
    """Calculate monthly metrics for each historical momentum segment."""

    for path in [HISTORY_PATH, PREDICTIONS_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    history = pd.read_parquet(HISTORY_PATH)

    predictions = pd.read_csv(
        PREDICTIONS_PATH,
        parse_dates=["month_start"],
    )

    if history.empty or predictions.empty:
        raise ValueError("Input datasets cannot be empty.")

    history["month_start"] = pd.to_datetime(history["month_start"])

    momentum = calculate_momentum(history)

    analysis = predictions.merge(
        momentum,
        on="product_key",
        how="left",
        validate="many_to_one",
    )

    if analysis["momentum_segment"].isna().any():
        raise ValueError("Some prediction products have no momentum segment.")

    analysis["error"] = analysis["predicted_demand"] - analysis["monthly_units_sold"]

    analysis["absolute_error"] = analysis["error"].abs()

    results = (
        analysis.groupby(
            ["month_start", "momentum_segment"],
            observed=True,
        )
        .agg(
            product_count=("product_key", "nunique"),
            actual_demand=("monthly_units_sold", "sum"),
            predicted_demand=("predicted_demand", "sum"),
            total_error=("error", "sum"),
            absolute_error=("absolute_error", "sum"),
        )
        .reset_index()
    )

    results["wape_pct"] = np.where(
        results["actual_demand"] > 0,
        results["absolute_error"] / results["actual_demand"] * 100,
        np.nan,
    )

    results["bias_pct"] = np.where(
        results["actual_demand"] > 0,
        results["total_error"] / results["actual_demand"] * 100,
        np.nan,
    )

    results = results.sort_values(["month_start", "momentum_segment"])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)

    print("\nMONTHLY TEST PERFORMANCE BY HISTORICAL MOMENTUM")
    print("=" * 110)

    print(
        results.to_string(
            index=False,
            float_format="%.2f",
        )
    )

    print(f"\nReport saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
