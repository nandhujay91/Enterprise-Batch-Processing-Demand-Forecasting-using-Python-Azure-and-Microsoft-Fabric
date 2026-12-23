"""Analyze Random Forest forecasting errors by product."""

from pathlib import Path

import numpy as np
import pandas as pd

from enterprise_batch_processing.forecasting.models import (
    RandomForestDemandForecaster,
)

DATA_DIR = Path("data/processed/forecasting")
REPORT_DIR = Path("reports/forecasting")

TARGET_COLUMN = "monthly_units_sold"
IDENTIFIER_COLUMNS = ["product_key", "month_start"]

FEATURE_COLUMNS = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_6",
    "lag_12",
    "rolling_mean_3",
    "rolling_mean_6",
    "rolling_std_3",
    "year",
    "month",
]


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load prepared training and validation datasets."""

    train_path = DATA_DIR / "train.parquet"
    validation_path = DATA_DIR / "validation.parquet"

    if not train_path.exists() or not validation_path.exists():
        raise FileNotFoundError(
            "Training or validation forecasting dataset is missing."
        )

    train_data = pd.read_parquet(train_path)
    validation_data = pd.read_parquet(validation_path)

    if train_data.empty or validation_data.empty:
        raise ValueError("Training and validation data cannot be empty.")

    return train_data, validation_data


def main() -> None:
    """Generate product-level forecasting error analysis."""

    train_data, validation_data = load_datasets()

    print("Training Random Forest model...")

    model = RandomForestDemandForecaster(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        train_data[FEATURE_COLUMNS],
        train_data[TARGET_COLUMN],
    )

    predictions = model.predict(validation_data[FEATURE_COLUMNS])

    error_data = validation_data[IDENTIFIER_COLUMNS].copy()

    error_data["actual"] = validation_data[TARGET_COLUMN].to_numpy()
    error_data["predicted"] = predictions

    error_data["absolute_error"] = (
        error_data["actual"] - error_data["predicted"]
    ).abs()

    error_data["squared_error"] = (error_data["actual"] - error_data["predicted"]) ** 2

    error_data["forecast_bias"] = error_data["predicted"] - error_data["actual"]

    product_errors = (
        error_data.groupby("product_key")
        .agg(
            validation_months=("actual", "count"),
            actual_demand=("actual", "sum"),
            predicted_demand=("predicted", "sum"),
            total_absolute_error=("absolute_error", "sum"),
            mae=("absolute_error", "mean"),
            mse=("squared_error", "mean"),
            bias=("forecast_bias", "mean"),
        )
        .reset_index()
    )

    product_errors["rmse"] = np.sqrt(product_errors["mse"])

    product_errors["wape"] = np.where(
        product_errors["actual_demand"] > 0,
        (product_errors["total_absolute_error"] / product_errors["actual_demand"])
        * 100,
        np.nan,
    )

    product_errors["bias_direction"] = np.select(
        [
            product_errors["bias"] > 0,
            product_errors["bias"] < 0,
        ],
        [
            "Overforecast",
            "Underforecast",
        ],
        default="Balanced",
    )

    product_errors = product_errors.drop(columns=["mse"])

    product_errors = product_errors.sort_values(
        "total_absolute_error",
        ascending=False,
    ).reset_index(drop=True)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = REPORT_DIR / "product_level_forecasting_errors.csv"

    product_errors.to_csv(output_path, index=False)

    print("\nPRODUCT-LEVEL FORECASTING ERROR ANALYSIS")
    print("=" * 90)

    print(
        product_errors[
            [
                "product_key",
                "actual_demand",
                "predicted_demand",
                "mae",
                "rmse",
                "wape",
                "bias_direction",
            ]
        ]
        .head(15)
        .to_string(index=False)
    )

    print("\nProducts analyzed:", len(product_errors))
    print("Report saved to:", output_path)


if __name__ == "__main__":
    main()
