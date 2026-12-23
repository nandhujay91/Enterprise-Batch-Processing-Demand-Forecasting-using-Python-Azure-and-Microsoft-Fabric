"""Analyze monthly forecast bias by historical volatility segment."""

from pathlib import Path

import numpy as np
import pandas as pd

GOLD_PATH = Path("data/gold/forecasting_dataset.parquet")
PREDICTIONS_PATH = Path("reports/forecasting/final_test_predictions.csv")
REPORT_DIR = Path("reports/forecasting")

TARGET_COLUMN = "monthly_units_sold"
PREDICTION_COLUMN = "predicted_demand"

VOLATILITY_LABELS = [
    "Low volatility",
    "Medium volatility",
    "High volatility",
    "Very high volatility",
]


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load historical demand and final test predictions."""

    for path in [GOLD_PATH, PREDICTIONS_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    history = pd.read_parquet(GOLD_PATH)
    predictions = pd.read_csv(
        PREDICTIONS_PATH,
        parse_dates=["month_start"],
    )

    if history.empty or predictions.empty:
        raise ValueError("Input datasets cannot be empty.")

    history["month_start"] = pd.to_datetime(history["month_start"])

    return history, predictions


def calculate_volatility_segments(
    history: pd.DataFrame,
) -> pd.DataFrame:
    """Assign volatility groups using pre-test historical demand only."""

    pre_test_history = history.loc[
        history["month_start"] < pd.Timestamp("2011-09-01")
    ].copy()

    stats = (
        pre_test_history.groupby("product_key")[TARGET_COLUMN]
        .agg(
            average_demand="mean",
            demand_std="std",
        )
        .reset_index()
    )

    stats["cv"] = stats["demand_std"] / stats["average_demand"]

    stats["cv"] = stats["cv"].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    stats = stats.dropna(subset=["cv"]).copy()

    stats["volatility_segment"] = pd.qcut(
        stats["cv"],
        q=4,
        labels=VOLATILITY_LABELS,
    )

    return stats[["product_key", "volatility_segment"]]


def main() -> None:
    """Calculate monthly metrics for each volatility segment."""

    history, predictions = load_data()

    segments = calculate_volatility_segments(history)

    evaluation = predictions.merge(
        segments,
        on="product_key",
        how="left",
        validate="many_to_one",
    )

    if evaluation["volatility_segment"].isna().any():
        raise ValueError("Some test products have no volatility segment.")

    evaluation["error"] = evaluation[PREDICTION_COLUMN] - evaluation[TARGET_COLUMN]

    evaluation["absolute_error"] = evaluation["error"].abs()

    results = (
        evaluation.groupby(
            ["month_start", "volatility_segment"],
            observed=True,
        )
        .agg(
            product_count=("product_key", "nunique"),
            test_rows=(TARGET_COLUMN, "size"),
            actual_demand=(TARGET_COLUMN, "sum"),
            predicted_demand=(PREDICTION_COLUMN, "sum"),
            absolute_error=("absolute_error", "sum"),
            total_error=("error", "sum"),
        )
        .reset_index()
    )

    results["WAPE"] = np.where(
        results["actual_demand"] > 0,
        results["absolute_error"] / results["actual_demand"] * 100,
        np.nan,
    )

    results["bias_pct"] = np.where(
        results["actual_demand"] > 0,
        results["total_error"] / results["actual_demand"] * 100,
        np.nan,
    )

    results["MAE"] = results["absolute_error"] / results["test_rows"]

    results = results.sort_values(["month_start", "volatility_segment"])

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = REPORT_DIR / "monthly_bias_by_volatility.csv"

    results.to_csv(output_path, index=False)

    print("\nMONTHLY FORECAST BIAS BY VOLATILITY")
    print("=" * 110)

    print(
        results[
            [
                "month_start",
                "volatility_segment",
                "product_count",
                "actual_demand",
                "predicted_demand",
                "MAE",
                "WAPE",
                "bias_pct",
            ]
        ].to_string(
            index=False,
            float_format="%.2f",
        )
    )

    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
