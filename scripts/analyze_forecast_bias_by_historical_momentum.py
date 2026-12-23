"""Analyze final test forecast bias by historical demand momentum."""

from pathlib import Path

import numpy as np
import pandas as pd

HISTORY_PATH = Path("data/gold/forecasting_dataset.parquet")
PREDICTIONS_PATH = Path("reports/forecasting/final_test_predictions.csv")
OUTPUT_PATH = Path("reports/forecasting/final_test_by_historical_momentum.csv")

EARLIER_START = pd.Timestamp("2011-03-01")
EARLIER_END = pd.Timestamp("2011-06-01")
RECENT_START = pd.Timestamp("2011-06-01")
RECENT_END = pd.Timestamp("2011-09-01")
MOMENTUM_THRESHOLD = 0.20


def calculate_historical_momentum(history: pd.DataFrame) -> pd.DataFrame:
    """Calculate demand momentum using pre-test historical observations."""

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

    momentum = pd.concat([earlier, recent], axis=1).reset_index()

    momentum["momentum_pct"] = (
        (momentum["recent_average_demand"] - momentum["earlier_average_demand"])
        / momentum["earlier_average_demand"].replace(0, np.nan)
        * 100
    )

    conditions = [
        (
            (momentum["earlier_average_demand"] == 0)
            & (momentum["recent_average_demand"] > 0)
        ),
        (
            (momentum["earlier_average_demand"] == 0)
            & (momentum["recent_average_demand"] == 0)
        ),
        (momentum["momentum_pct"] < -MOMENTUM_THRESHOLD * 100),
        (momentum["momentum_pct"] > MOMENTUM_THRESHOLD * 100),
    ]

    labels = [
        "Emerging demand",
        "No historical demand",
        "Declining demand",
        "Growing demand",
    ]

    momentum["momentum_segment"] = "Stable demand"

    for condition, label in zip(conditions, labels, strict=True):
        momentum.loc[condition, "momentum_segment"] = label

    return momentum


def main() -> None:
    """Evaluate test forecast errors by historical momentum."""

    history = pd.read_parquet(HISTORY_PATH)
    predictions = pd.read_csv(PREDICTIONS_PATH)

    history["month_start"] = pd.to_datetime(history["month_start"])
    predictions["month_start"] = pd.to_datetime(predictions["month_start"])

    momentum = calculate_historical_momentum(history)

    test_errors = predictions.copy()
    test_errors["error"] = (
        test_errors["predicted_demand"] - test_errors["monthly_units_sold"]
    )
    test_errors["absolute_error"] = test_errors["error"].abs()

    product_errors = (
        test_errors.groupby("product_key")
        .agg(
            actual_demand=("monthly_units_sold", "sum"),
            predicted_demand=("predicted_demand", "sum"),
            total_error=("error", "sum"),
            total_absolute_error=("absolute_error", "sum"),
        )
        .reset_index()
    )

    analysis = product_errors.merge(
        momentum,
        on="product_key",
        how="left",
        validate="one_to_one",
    )

    if analysis["momentum_segment"].isna().any():
        raise ValueError("Some test products have no historical momentum segment.")

    results = (
        analysis.groupby("momentum_segment", observed=True)
        .agg(
            product_count=("product_key", "nunique"),
            actual_demand=("actual_demand", "sum"),
            predicted_demand=("predicted_demand", "sum"),
            total_error=("total_error", "sum"),
            total_absolute_error=("total_absolute_error", "sum"),
            average_earlier_demand=("earlier_average_demand", "mean"),
            average_recent_demand=("recent_average_demand", "mean"),
            average_momentum_pct=("momentum_pct", "mean"),
        )
        .reset_index()
    )

    results["wape_pct"] = (
        results["total_absolute_error"]
        / results["actual_demand"].replace(0, np.nan)
        * 100
    )

    results["bias_pct"] = (
        results["total_error"] / results["actual_demand"].replace(0, np.nan) * 100
    )

    results = results.sort_values("momentum_segment")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)

    print("\nFINAL TEST PERFORMANCE BY HISTORICAL DEMAND MOMENTUM")
    print("=" * 115)
    print(results.round(2).to_string(index=False))
    print(f"\nReport saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
