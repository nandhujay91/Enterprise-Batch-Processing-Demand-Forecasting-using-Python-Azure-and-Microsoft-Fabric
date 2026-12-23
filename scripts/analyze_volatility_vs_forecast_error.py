"""Analyze the relationship between demand volatility and forecast errors."""

from pathlib import Path

import numpy as np
import pandas as pd

GOLD_PATH = Path("data/gold/forecasting_dataset.parquet")
VALIDATION_PATH = Path("data/processed/forecasting/validation.parquet")
REPORT_DIR = Path("reports/forecasting")

TARGET_COLUMN = "monthly_units_sold"
PREDICTION_COLUMN = "predicted"


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load historical and validation forecasting data."""

    for path in [GOLD_PATH, VALIDATION_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

    history = pd.read_parquet(GOLD_PATH)
    validation = pd.read_parquet(VALIDATION_PATH)

    if history.empty or validation.empty:
        raise ValueError("Forecasting datasets cannot be empty.")

    history["month_start"] = pd.to_datetime(history["month_start"])

    training_history = history.loc[
        history["month_start"] < pd.Timestamp("2011-07-01")
    ].copy()

    return training_history, validation


def calculate_product_volatility(history: pd.DataFrame) -> pd.DataFrame:
    """Calculate product-level demand volatility from training history."""

    volatility = (
        history.groupby("product_key")[TARGET_COLUMN]
        .agg(
            average_demand="mean",
            demand_std="std",
            zero_month_share=lambda values: (values == 0).mean(),
        )
        .reset_index()
    )

    volatility["cv"] = volatility["demand_std"] / volatility["average_demand"]

    volatility["cv"] = volatility["cv"].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return volatility


def calculate_product_errors(
    validation: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate product-level validation errors using naive forecasts."""

    history = pd.read_parquet(GOLD_PATH)

    history["month_start"] = pd.to_datetime(history["month_start"])

    training_history = history.loc[
        history["month_start"] < pd.Timestamp("2011-07-01")
    ].copy()

    last_demand = (
        training_history.sort_values("month_start")
        .groupby("product_key")
        .tail(1)[["product_key", TARGET_COLUMN]]
        .rename(columns={TARGET_COLUMN: PREDICTION_COLUMN})
    )

    evaluation = validation.merge(
        last_demand,
        on="product_key",
        how="left",
        validate="many_to_one",
    )

    if evaluation[PREDICTION_COLUMN].isna().any():
        raise ValueError("Some validation products have no training history.")

    evaluation["absolute_error"] = (
        evaluation[TARGET_COLUMN] - evaluation[PREDICTION_COLUMN]
    ).abs()

    product_errors = (
        evaluation.groupby("product_key")
        .agg(
            actual_demand=(TARGET_COLUMN, "sum"),
            total_absolute_error=("absolute_error", "sum"),
            mean_absolute_error=("absolute_error", "mean"),
        )
        .reset_index()
    )

    product_errors["wape"] = np.where(
        product_errors["actual_demand"] > 0,
        (product_errors["total_absolute_error"] / product_errors["actual_demand"])
        * 100,
        np.nan,
    )

    return product_errors


def main() -> None:
    """Analyze volatility against product-level forecast errors."""

    training_history, validation = load_data()

    volatility = calculate_product_volatility(training_history)
    errors = calculate_product_errors(validation)

    analysis = volatility.merge(
        errors,
        on="product_key",
        how="inner",
        validate="one_to_one",
    )

    analysis = analysis.dropna(subset=["cv", "wape"]).copy()

    if analysis.empty:
        raise ValueError("No products have valid volatility and error metrics.")

    analysis["volatility_segment"] = pd.qcut(
        analysis["cv"],
        q=4,
        labels=[
            "Low volatility",
            "Medium volatility",
            "High volatility",
            "Very high volatility",
        ],
        duplicates="drop",
    )

    segment_summary = (
        analysis.groupby("volatility_segment", observed=True)
        .agg(
            product_count=("product_key", "nunique"),
            average_cv=("cv", "mean"),
            average_wape=("wape", "mean"),
            median_wape=("wape", "median"),
            total_actual_demand=("actual_demand", "sum"),
        )
        .reset_index()
    )

    segment_summary["weighted_wape"] = (
        analysis.groupby("volatility_segment", observed=True)
        .apply(
            lambda group: (
                group["total_absolute_error"].sum() / group["actual_demand"].sum() * 100
                if group["actual_demand"].sum() > 0
                else np.nan
            ),
            include_groups=False,
        )
        .to_numpy()
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    product_output = REPORT_DIR / "volatility_vs_forecast_error.csv"
    segment_output = REPORT_DIR / "volatility_segment_summary.csv"

    analysis.to_csv(product_output, index=False)
    segment_summary.to_csv(segment_output, index=False)

    correlation = analysis["cv"].corr(analysis["wape"], method="spearman")

    print("\nVOLATILITY VS FORECAST ERROR")
    print("=" * 75)

    print(f"Products analyzed: {len(analysis)}")
    print(f"Spearman correlation (CV vs WAPE): {correlation:.3f}")

    print("\nFORECAST ERROR BY VOLATILITY SEGMENT")
    print(segment_summary.to_string(index=False, float_format="%.2f"))

    print(f"\nProduct report saved to: {product_output}")
    print(f"Segment report saved to: {segment_output}")


if __name__ == "__main__":
    main()
