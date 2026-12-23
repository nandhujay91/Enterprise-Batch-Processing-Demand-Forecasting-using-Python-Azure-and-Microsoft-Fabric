"""Analyze demand patterns for low-volume products."""

from pathlib import Path

import pandas as pd

GOLD_PATH = Path("data/gold/forecasting_dataset.parquet")
REPORT_DIR = Path("reports/forecasting")

TARGET_COLUMN = "monthly_units_sold"


def load_training_history() -> pd.DataFrame:
    """Load historical demand using only the training period."""

    if not GOLD_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {GOLD_PATH}")

    history = pd.read_parquet(GOLD_PATH)

    if history.empty:
        raise ValueError("Historical demand dataset is empty.")

    history["month_start"] = pd.to_datetime(history["month_start"])

    training_history = history.loc[
        history["month_start"] < pd.Timestamp("2011-07-01")
    ].copy()

    if training_history.empty:
        raise ValueError("Training history cannot be empty.")

    return training_history


def identify_low_demand_products(
    history: pd.DataFrame,
) -> pd.DataFrame:
    """Identify low-demand products using training-period demand."""

    stats = (
        history.groupby("product_key")
        .agg(
            average_monthly_demand=(TARGET_COLUMN, "mean"),
            zero_month_share=(
                TARGET_COLUMN,
                lambda values: (values == 0).mean(),
            ),
        )
        .reset_index()
    )

    regular = stats.loc[stats["zero_month_share"] < 0.5].copy()

    if regular.empty:
        raise ValueError("No regular-demand products were found.")

    number_of_groups = min(
        3,
        regular["average_monthly_demand"].nunique(),
    )

    if number_of_groups < 2:
        raise ValueError("Not enough demand variation to create segments.")

    labels = ["Low", "Medium", "High"][-number_of_groups:]

    regular["demand_segment"] = pd.qcut(
        regular["average_monthly_demand"],
        q=number_of_groups,
        labels=labels,
        duplicates="drop",
    ).astype(str)

    low_products = regular.loc[
        regular["demand_segment"] == "Low",
        ["product_key"],
    ]

    return low_products


def analyze_low_demand_patterns(
    history: pd.DataFrame,
    low_products: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate demand frequency and variability for low-demand products."""

    low_history = history.merge(
        low_products,
        on="product_key",
        how="inner",
        validate="many_to_one",
    )

    patterns = (
        low_history.groupby("product_key")
        .agg(
            average_monthly_demand=(TARGET_COLUMN, "mean"),
            median_monthly_demand=(TARGET_COLUMN, "median"),
            standard_deviation=(TARGET_COLUMN, "std"),
            zero_month_share=(
                TARGET_COLUMN,
                lambda values: (values == 0).mean(),
            ),
            active_months=(
                TARGET_COLUMN,
                lambda values: (values > 0).sum(),
            ),
            total_months=(TARGET_COLUMN, "count"),
            total_units_sold=(TARGET_COLUMN, "sum"),
        )
        .reset_index()
    )

    patterns["demand_frequency"] = patterns["active_months"] / patterns["total_months"]

    patterns["coefficient_of_variation"] = (
        patterns["standard_deviation"] / patterns["average_monthly_demand"]
    )

    patterns["coefficient_of_variation"] = patterns["coefficient_of_variation"].fillna(
        0
    )

    return patterns


def main() -> None:
    """Run low-demand product pattern analysis."""

    history = load_training_history()

    low_products = identify_low_demand_products(history)

    patterns = analyze_low_demand_patterns(history, low_products)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = REPORT_DIR / "low_demand_patterns.csv"

    patterns.to_csv(output_path, index=False)

    print("\nLOW-DEMAND PRODUCT PATTERN ANALYSIS")
    print("=" * 75)

    print(f"Products analyzed: {len(patterns)}")
    print(f"Average zero-month share: {patterns['zero_month_share'].mean():.2%}")
    print(f"Average demand frequency: {patterns['demand_frequency'].mean():.2%}")
    print(
        f"Average coefficient of variation: "
        f"{patterns['coefficient_of_variation'].mean():.2f}"
    )

    print("\nZERO-MONTH SHARE DISTRIBUTION")
    print(
        patterns["zero_month_share"]
        .describe(percentiles=[0.25, 0.50, 0.75])
        .to_string()
    )

    print("\nDEMAND FREQUENCY DISTRIBUTION")
    print(
        patterns["demand_frequency"]
        .describe(percentiles=[0.25, 0.50, 0.75])
        .to_string()
    )

    print("\nTOP 10 PRODUCTS BY DEMAND VARIABILITY")
    print(
        patterns.nlargest(10, "coefficient_of_variation")[
            [
                "product_key",
                "average_monthly_demand",
                "zero_month_share",
                "demand_frequency",
                "coefficient_of_variation",
            ]
        ].to_string(
            index=False,
            float_format="%.2f",
        )
    )

    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
