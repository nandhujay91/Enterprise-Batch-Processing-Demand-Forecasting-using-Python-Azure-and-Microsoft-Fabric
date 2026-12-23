"""Evaluate the selected forecasting model on the untouched test dataset."""

from pathlib import Path

import pandas as pd

from enterprise_batch_processing.forecasting.evaluation import (
    calculate_forecasting_metrics,
)
from enterprise_batch_processing.forecasting.models import (
    RandomForestDemandForecaster,
)

DATA_DIR = Path("data/processed/forecasting")
REPORT_DIR = Path("reports/forecasting")

TRAIN_PATH = DATA_DIR / "train.parquet"
VALIDATION_PATH = DATA_DIR / "validation.parquet"
TEST_PATH = DATA_DIR / "test.parquet"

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

TARGET_COLUMN = "monthly_units_sold"


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load development and untouched test datasets."""

    required_paths = [
        TRAIN_PATH,
        VALIDATION_PATH,
        TEST_PATH,
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

    train = pd.read_parquet(TRAIN_PATH)
    validation = pd.read_parquet(VALIDATION_PATH)
    test = pd.read_parquet(TEST_PATH)

    if train.empty or validation.empty or test.empty:
        raise ValueError("Forecasting datasets cannot be empty.")

    for name, dataset in [
        ("train", train),
        ("validation", validation),
        ("test", test),
    ]:
        missing_columns = [
            column
            for column in [*FEATURE_COLUMNS, TARGET_COLUMN]
            if column not in dataset.columns
        ]

        if missing_columns:
            raise ValueError(f"{name} dataset is missing columns: {missing_columns}")

    return pd.concat(
        [train, validation],
        ignore_index=True,
    ), test


def main() -> None:
    """Train the selected model and evaluate it on test data."""

    training_data, test_data = load_datasets()

    print("FINAL FORECASTING MODEL EVALUATION")
    print("=" * 65)

    print(f"Final training rows: {len(training_data):,}")
    print(f"Test rows: {len(test_data):,}")

    print("\nTraining Random Forest on train + validation data...")

    final_model = RandomForestDemandForecaster(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    final_model.fit(
        training_data[FEATURE_COLUMNS],
        training_data[TARGET_COLUMN],
    )

    print("Generating test predictions...")

    predictions = final_model.predict(test_data[FEATURE_COLUMNS])

    metrics = calculate_forecasting_metrics(
        test_data[TARGET_COLUMN],
        pd.Series(predictions, index=test_data.index),
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    metrics_report = pd.DataFrame(
        [
            {
                "model": "Random Forest",
                "training_rows": len(training_data),
                "test_rows": len(test_data),
                **metrics,
            }
        ]
    )

    metrics_path = REPORT_DIR / "final_test_metrics.csv"

    metrics_report.to_csv(metrics_path, index=False)

    prediction_report = test_data[["product_key", "month_start", TARGET_COLUMN]].copy()

    prediction_report["predicted_demand"] = predictions

    prediction_path = REPORT_DIR / "final_test_predictions.csv"

    prediction_report.to_csv(
        prediction_path,
        index=False,
    )

    print("\nFINAL TEST PERFORMANCE")
    print("=" * 65)

    print(
        metrics_report.to_string(
            index=False,
            float_format="%.2f",
        )
    )

    print(f"\nMetrics report saved to: {metrics_path}")
    print(f"Prediction report saved to: {prediction_path}")


if __name__ == "__main__":
    main()
