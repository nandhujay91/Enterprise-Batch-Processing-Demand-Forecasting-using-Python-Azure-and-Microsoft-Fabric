"""Analyze forecasting performance by product demand segment."""

from pathlib import Path

import numpy as np
import pandas as pd

GOLD_PATH = Path("data/gold/forecasting_dataset.parquet")
ERROR_PATH = Path("reports/forecasting/product_level_forecasting_errors.csv")
OUTPUT_PATH = Path("reports/forecasting/demand_segment_performance.csv")


def classify_demand(history: pd.DataFrame) -> pd.DataFrame:
    """Classify products using training-period demand behaviour."""

    stats = (
        history.groupby("product_key")
        .agg(
            average_monthly_demand=("monthly_units_sold", "mean"),
            demand_std=("monthly_units_sold", "std"),
            zero_month_share=(
                "monthly_units_sold",
                lambda values: (values == 0).mean(),
            ),
        )
        .reset_index()
    )

    stats["coefficient_of_variation"] = stats["demand_std"] / stats[
        "average_monthly_demand"
    ].replace(0, np.nan)

    intermittent = stats["zero_month_share"] >= 0.5

    stats["demand_segment"] = "Regular"

    stats.loc[intermittent, "demand_segment"] = "Intermittent"

    regular = stats.loc[~intermittent].copy()

    if not regular.empty:
        number_of_groups = min(3, regular["average_monthly_demand"].nunique())

        if number_of_groups > 1:
            labels = ["Low", "Medium", "High"][-number_of_groups:]

            volume_segments = pd.qcut(
                regular["average_monthly_demand"],
                q=number_of_groups,
                labels=labels,
                duplicates="drop",
            )

            stats.loc[regular.index, "demand_segment"] = volume_segments.astype(str)

    return stats


def main() -> None:
    """Evaluate forecast errors across demand segments."""

    if not GOLD_PATH.exists() or not ERROR_PATH.exists():
        raise FileNotFoundError(
            "Gold forecasting data or product error report is missing."
        )

    history = pd.read_parquet(GOLD_PATH)
    errors = pd.read_csv(ERROR_PATH)

    history["month_start"] = pd.to_datetime(history["month_start"])

    training_history = history.loc[
        history["month_start"] < pd.Timestamp("2011-07-01")
    ].copy()

    demand_segments = classify_demand(training_history)

    analysis = errors.merge(
        demand_segments,
        on="product_key",
        how="left",
        validate="one_to_one",
    )

    if analysis["demand_segment"].isna().any():
        raise ValueError("Some validation products have no matching training history.")

    segment_results = (
        analysis.groupby("demand_segment", observed=True)
        .agg(
            product_count=("product_key", "nunique"),
            actual_demand=("actual_demand", "sum"),
            predicted_demand=("predicted_demand", "sum"),
            total_absolute_error=("total_absolute_error", "sum"),
            mean_product_wape=("wape", "mean"),
            average_monthly_demand=("average_monthly_demand", "mean"),
            average_zero_month_share=("zero_month_share", "mean"),
            average_cv=("coefficient_of_variation", "mean"),
        )
        .reset_index()
    )

    segment_results["wape"] = (
        segment_results["total_absolute_error"]
        / segment_results["actual_demand"].replace(0, np.nan)
        * 100
    )

    segment_results["bias_pct"] = (
        (segment_results["predicted_demand"] - segment_results["actual_demand"])
        / segment_results["actual_demand"].replace(0, np.nan)
        * 100
    )

    segment_results = segment_results.sort_values(
        "wape",
        ascending=False,
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    segment_results.to_csv(OUTPUT_PATH, index=False)

    print("\nFORECASTING PERFORMANCE BY DEMAND SEGMENT")
    print("=" * 100)

    print(segment_results.to_string(index=False, float_format="%.2f"))

    print(f"\nReport saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
