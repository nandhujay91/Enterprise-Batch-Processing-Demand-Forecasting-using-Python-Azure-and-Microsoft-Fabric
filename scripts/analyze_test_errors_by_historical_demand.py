"""Analyze final test forecast errors by historical product demand."""

from pathlib import Path

import numpy as np
import pandas as pd

GOLD_PATH = Path("data/gold/forecasting_dataset.parquet")
ERROR_PATH = Path("reports/forecasting/final_test_product_errors.csv")
OUTPUT_PATH = Path("reports/forecasting/final_test_by_historical_demand.csv")

TRAINING_END = pd.Timestamp("2011-07-01")


def classify_historical_demand(history: pd.DataFrame) -> pd.DataFrame:
    """Classify products using historical training-period demand only."""

    stats = (
        history.groupby("product_key")
        .agg(
            average_monthly_demand=("monthly_units_sold", "mean"),
            zero_month_share=(
                "monthly_units_sold",
                lambda values: (values == 0).mean(),
            ),
        )
        .reset_index()
    )

    intermittent = stats["zero_month_share"] >= 0.5
    stats["demand_segment"] = "Regular"

    stats.loc[intermittent, "demand_segment"] = "Intermittent"

    regular = stats.loc[~intermittent].copy()

    if not regular.empty:
        group_count = min(
            3,
            regular["average_monthly_demand"].nunique(),
        )

        if group_count > 1:
            labels = ["Low", "Medium", "High"][-group_count:]

            stats.loc[regular.index, "demand_segment"] = pd.qcut(
                regular["average_monthly_demand"],
                q=group_count,
                labels=labels,
                duplicates="drop",
            ).astype(str)

    return stats


def main() -> None:
    """Evaluate test errors across historical demand segments."""

    history = pd.read_parquet(GOLD_PATH)
    errors = pd.read_csv(ERROR_PATH)

    history["month_start"] = pd.to_datetime(history["month_start"])

    training_history = history.loc[history["month_start"] < TRAINING_END].copy()

    segments = classify_historical_demand(training_history)

    analysis = errors.merge(
        segments,
        on="product_key",
        how="left",
        validate="one_to_one",
    )

    if analysis["demand_segment"].isna().any():
        raise ValueError("Some test products have no historical demand segment.")

    results = (
        analysis.groupby("demand_segment", observed=True)
        .agg(
            product_count=("product_key", "nunique"),
            actual_demand=("actual_demand", "sum"),
            predicted_demand=("predicted_demand", "sum"),
            total_absolute_error=("total_absolute_error", "sum"),
            average_historical_demand=("average_monthly_demand", "mean"),
            average_zero_month_share=("zero_month_share", "mean"),
        )
        .reset_index()
    )

    results["wape_pct"] = (
        results["total_absolute_error"]
        / results["actual_demand"].replace(0, np.nan)
        * 100
    )

    results["bias_pct"] = (
        (results["predicted_demand"] - results["actual_demand"])
        / results["actual_demand"].replace(0, np.nan)
        * 100
    )

    results = results.sort_values("average_historical_demand")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)

    print("\nFINAL TEST PERFORMANCE BY HISTORICAL DEMAND")
    print("=" * 100)
    print(results.to_string(index=False, float_format="%.2f"))
    print(f"\nReport saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
