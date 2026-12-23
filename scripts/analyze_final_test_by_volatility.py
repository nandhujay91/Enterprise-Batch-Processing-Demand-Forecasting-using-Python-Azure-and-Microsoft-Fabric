"""Analyze final test forecasting performance by volatility segment."""

from pathlib import Path

import numpy as np
import pandas as pd

GOLD_PATH = Path("data/gold/forecasting_dataset.parquet")
PREDICTIONS_PATH = Path("reports/forecasting/final_test_predictions.csv")
REPORT_DIR = Path("reports/forecasting")

TARGET_COLUMN = "monthly_units_sold"

VOLATILITY_LABELS = [
    "Low volatility",
    "Medium volatility",
    "High volatility",
    "Very high volatility",
]


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load training history and final test predictions."""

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
    """Calculate volatility segments from pre-test history only."""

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
    """Evaluate final test errors by volatility segment."""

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

    evaluation["absolute_error"] = (
        evaluation[TARGET_COLUMN] - evaluation["predicted_demand"]
    ).abs()

    results = []

    for segment_name, group in evaluation.groupby(
        "volatility_segment",
        observed=True,
    ):
        actual_total = group[TARGET_COLUMN].sum()
        absolute_error_total = group["absolute_error"].sum()

        wape = absolute_error_total / actual_total * 100 if actual_total > 0 else np.nan

        results.append(
            {
                "volatility_segment": str(segment_name),
                "product_count": group["product_key"].nunique(),
                "test_rows": len(group),
                "actual_demand": actual_total,
                "absolute_error": absolute_error_total,
                "MAE": group["absolute_error"].mean(),
                "RMSE": np.sqrt((group["absolute_error"] ** 2).mean()),
                "WAPE": wape,
            }
        )

    results_data = pd.DataFrame(results)

    output_path = REPORT_DIR / "final_test_by_volatility.csv"

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    results_data.to_csv(output_path, index=False)

    print("\nFINAL TEST PERFORMANCE BY VOLATILITY")
    print("=" * 90)

    print(
        results_data.to_string(
            index=False,
            float_format="%.2f",
        )
    )

    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
