"""Run and evaluate baseline monthly demand forecasting models."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

import pandas as pd

from enterprise_batch_processing.forecasting.baselines import (
    CrostonSBAForecaster,
    NaiveForecaster,
    SeasonalNaiveForecaster,
)
from enterprise_batch_processing.forecasting.evaluation import (
    calculate_forecasting_metrics,
)

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = PROJECT_ROOT / "data" / "gold" / "splits"
REPORT_DIR = PROJECT_ROOT / "reports" / "forecasting"


class Forecaster(Protocol):
    """Interface shared by baseline forecasting models."""

    def fit(self, train: pd.DataFrame) -> Forecaster:
        """Fit the forecasting model."""
        ...

    def predict(self, future: pd.DataFrame) -> pd.DataFrame:
        """Generate forecasts."""
        ...


def run_baseline_experiment() -> None:
    """Run and evaluate baseline forecasting models."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    train_path = SPLIT_DIR / "train.parquet"
    validation_path = SPLIT_DIR / "validation.parquet"

    if not train_path.exists():
        raise FileNotFoundError(f"Training dataset not found: {train_path}")

    if not validation_path.exists():
        raise FileNotFoundError(f"Validation dataset not found: {validation_path}")

    train = pd.read_parquet(train_path)
    validation = pd.read_parquet(validation_path)

    LOGGER.info("Training rows: %s", len(train))
    LOGGER.info("Validation rows: %s", len(validation))

    target_column = "monthly_units_sold"

    models: dict[str, Forecaster] = {
        "Naive": NaiveForecaster(
            target_column=target_column,
        ),
        "Seasonal Naive": SeasonalNaiveForecaster(
            target_column=target_column,
            seasonal_period=12,
        ),
        "Croston SBA": CrostonSBAForecaster(
            target_column=target_column,
            alpha=0.1,
        ),
    }

    all_predictions: list[pd.DataFrame] = []
    metric_records: list[dict[str, float | str]] = []

    for model_name, model in models.items():
        LOGGER.info("Running model: %s", model_name)

        model.fit(train)

        predictions = model.predict(validation)

        evaluation_data = validation[
            ["product_key", "month_start", target_column]
        ].merge(
            predictions,
            on=["product_key", "month_start"],
            how="inner",
            validate="one_to_one",
        )

        if len(evaluation_data) != len(validation):
            raise ValueError(f"Prediction count mismatch for model: {model_name}")

        metrics = calculate_forecasting_metrics(
            actual=evaluation_data[target_column],
            predicted=evaluation_data["forecast"],
        )

        metric_records.append(
            {
                "model": model_name,
                **metrics,
            }
        )

        evaluation_data["model"] = model_name
        all_predictions.append(evaluation_data)

        LOGGER.info(
            "%s | MAE: %.4f | RMSE: %.4f | WAPE: %.2f%%",
            model_name,
            metrics["MAE"],
            metrics["RMSE"],
            metrics["WAPE"],
        )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    metrics_df = pd.DataFrame(metric_records)
    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    metrics_path = REPORT_DIR / "baseline_metrics.csv"
    predictions_path = REPORT_DIR / "baseline_predictions.parquet"

    metrics_df.to_csv(metrics_path, index=False)
    predictions_df.to_parquet(predictions_path, index=False)

    LOGGER.info("Baseline evaluation completed.")
    LOGGER.info("Metrics saved to: %s", metrics_path)
    LOGGER.info("Predictions saved to: %s", predictions_path)

    print("\nBASELINE FORECASTING RESULTS")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    run_baseline_experiment()
