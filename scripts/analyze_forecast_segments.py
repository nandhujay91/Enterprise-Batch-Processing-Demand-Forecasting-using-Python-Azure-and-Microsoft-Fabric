"""Evaluate baseline forecasting performance by demand segment."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import cast

import pandas as pd

from enterprise_batch_processing.forecasting.evaluation import (
    calculate_forecasting_metrics,
)

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = PROJECT_ROOT / "data" / "gold" / "splits"
REPORT_DIR = PROJECT_ROOT / "reports" / "forecasting"


def assign_demand_segment(zero_pct: float) -> str:
    """Assign a product to a demand intermittency segment."""
    if zero_pct == 0:
        return "No zero demand"
    if zero_pct <= 25:
        return "Low intermittency"
    if zero_pct <= 50:
        return "Medium intermittency"
    return "High intermittency"


def main() -> None:
    """Evaluate models separately for each demand segment."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    train_path = SPLIT_DIR / "train.parquet"
    predictions_path = REPORT_DIR / "baseline_predictions.parquet"

    if not train_path.exists():
        raise FileNotFoundError(f"Training dataset not found: {train_path}")

    if not predictions_path.exists():
        raise FileNotFoundError(f"Baseline predictions not found: {predictions_path}")

    train = pd.read_parquet(train_path)
    predictions = pd.read_parquet(predictions_path)

    required_train_columns = {
        "product_key",
        "monthly_units_sold",
    }
    required_prediction_columns = {
        "product_key",
        "month_start",
        "monthly_units_sold",
        "forecast",
        "model",
    }

    missing_train = required_train_columns.difference(train.columns)
    missing_predictions = required_prediction_columns.difference(predictions.columns)

    if missing_train:
        raise ValueError(
            f"Training dataset is missing columns: {sorted(missing_train)}"
        )

    if missing_predictions:
        raise ValueError(
            f"Prediction dataset is missing columns: {sorted(missing_predictions)}"
        )

    if train.empty or predictions.empty:
        raise ValueError("Training and prediction datasets must not be empty.")

    product_segments = (
        train.groupby("product_key")["monthly_units_sold"]
        .apply(lambda demand: (demand == 0).mean() * 100)
        .rename("zero_demand_pct")
        .reset_index()
    )

    product_segments["demand_segment"] = product_segments["zero_demand_pct"].apply(
        assign_demand_segment
    )

    evaluation_data = predictions.merge(
        product_segments[["product_key", "demand_segment"]],
        on="product_key",
        how="left",
        validate="many_to_one",
    )

    if evaluation_data["demand_segment"].isna().any():
        raise ValueError("Some products have no demand segment.")

    records: list[dict[str, str | float | int]] = []

    grouped = evaluation_data.groupby(
        ["model", "demand_segment"],
        sort=True,
    )

    for (model, segment), group in grouped:
        metrics = calculate_forecasting_metrics(
            actual=group["monthly_units_sold"],
            predicted=group["forecast"],
        )

        records.append(
            {
                "model": str(model),
                "demand_segment": str(segment),
                "product_months": len(group),
                **cast(dict[str, float], metrics),
            }
        )

    results = pd.DataFrame(records)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = REPORT_DIR / "segment_metrics.csv"
    results.to_csv(output_path, index=False)

    LOGGER.info("Segment evaluation completed.")
    LOGGER.info("Results saved to: %s", output_path)

    print("\nFORECASTING PERFORMANCE BY DEMAND SEGMENT")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
