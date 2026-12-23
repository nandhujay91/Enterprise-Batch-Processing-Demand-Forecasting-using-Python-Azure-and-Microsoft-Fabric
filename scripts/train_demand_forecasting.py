"""Train and compare demand forecasting models."""

from pathlib import Path

import pandas as pd

from enterprise_batch_processing.features.forecasting_split import (
    ForecastingDataSplitter,
)
from enterprise_batch_processing.forecasting.baselines import (
    CrostonSBAForecaster,
    NaiveForecaster,
    SeasonalNaiveForecaster,
)
from enterprise_batch_processing.forecasting.evaluation import (
    calculate_forecasting_metrics,
)
from enterprise_batch_processing.forecasting.features import (
    DemandFeatureEngineer,
)
from enterprise_batch_processing.forecasting.models import (
    RandomForestDemandForecaster,
)

DATA_DIR = Path("data/processed/forecasting")
GOLD_DATA_PATH = Path("data/gold/forecasting_dataset.parquet")
REPORT_DIR = Path("reports/forecasting")

TARGET_COLUMN = "monthly_units_sold"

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

IDENTIFIER_COLUMNS = ["product_key", "month_start"]


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load prepared training and validation datasets."""

    train_path = DATA_DIR / "train.parquet"
    validation_path = DATA_DIR / "validation.parquet"

    if not train_path.exists():
        raise FileNotFoundError(f"Training dataset not found: {train_path}")

    if not validation_path.exists():
        raise FileNotFoundError(f"Validation dataset not found: {validation_path}")

    train_data = pd.read_parquet(train_path)
    validation_data = pd.read_parquet(validation_path)

    if train_data.empty or validation_data.empty:
        raise ValueError("Training and validation datasets cannot be empty.")

    required_columns = IDENTIFIER_COLUMNS + FEATURE_COLUMNS + [TARGET_COLUMN]

    for split_name, data in [
        ("training", train_data),
        ("validation", validation_data),
    ]:
        missing_columns = set(required_columns).difference(data.columns)

        if missing_columns:
            raise ValueError(
                f"{split_name} dataset is missing columns: {sorted(missing_columns)}"
            )

    return train_data, validation_data


def load_baseline_training_data() -> pd.DataFrame:
    """Load complete chronological training data for baseline models."""

    if not GOLD_DATA_PATH.exists():
        raise FileNotFoundError(f"Gold forecasting dataset not found: {GOLD_DATA_PATH}")

    data = pd.read_parquet(GOLD_DATA_PATH)

    if data.empty:
        raise ValueError("Gold forecasting dataset cannot be empty.")

    feature_engineer = DemandFeatureEngineer()
    featured_data = feature_engineer.transform(data)

    splitter = ForecastingDataSplitter()
    splits = splitter.split(featured_data)

    if splits.train.empty:
        raise ValueError("Baseline training dataset cannot be empty.")

    return splits.train


def evaluate_model(
    model_name: str,
    actual: pd.Series,
    predicted: pd.Series,
) -> dict[str, float | str]:
    """Calculate and display forecasting metrics."""

    if len(actual) != len(predicted):
        raise ValueError(
            f"{model_name}: Actual and predicted values have different lengths."
        )

    metrics = calculate_forecasting_metrics(actual, predicted)

    result: dict[str, float | str] = {
        "model": model_name,
        **metrics,
    }

    print(
        f"{model_name:<20}"
        f"{metrics['MAE']:>12.2f}"
        f"{metrics['RMSE']:>12.2f}"
        f"{metrics['WAPE']:>12.2f}%"
    )

    return result


def main() -> None:
    """Train models and compare their validation performance."""

    print("\nLoading forecasting datasets...")

    train_data, validation_data = load_datasets()

    baseline_train_data = load_baseline_training_data()

    print(f"Random Forest training rows: {len(train_data):,}")
    print(f"Baseline training rows: {len(baseline_train_data):,}")
    print(f"Validation rows: {len(validation_data):,}")

    print("\nTraining Random Forest model...")

    random_forest = RandomForestDemandForecaster(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    random_forest.fit(
        train_data[FEATURE_COLUMNS],
        train_data[TARGET_COLUMN],
    )

    predictions = random_forest.predict(validation_data[FEATURE_COLUMNS])

    results = []

    print("\nEvaluating forecasting models...\n")

    print(f"{'MODEL':<20}{'MAE':>12}{'RMSE':>12}{'WAPE':>13}")

    print("-" * 57)

    results.append(
        evaluate_model(
            "Random Forest",
            validation_data[TARGET_COLUMN],
            pd.Series(predictions),
        )
    )

    baseline_models = {
        "Naive": NaiveForecaster(),
        "Seasonal Naive": SeasonalNaiveForecaster(),
        "Croston SBA": CrostonSBAForecaster(),
    }

    for model_name, model in baseline_models.items():
        model.fit(baseline_train_data)

        baseline_predictions = model.predict(validation_data)

        results.append(
            evaluate_model(
                model_name,
                validation_data[TARGET_COLUMN],
                baseline_predictions["forecast"],
            )
        )

    results_data = pd.DataFrame(results)

    results_data = results_data.sort_values(
        "WAPE",
        ascending=True,
    ).reset_index(drop=True)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = REPORT_DIR / "validation_model_comparison.csv"

    results_data.to_csv(output_path, index=False)

    print("\n" + "=" * 65)
    print("VALIDATION MODEL COMPARISON")
    print("=" * 65)

    print(results_data.to_string(index=False))

    print(f"\nBest model by WAPE: {results_data.iloc[0]['model']}")
    print(f"Report saved to: {output_path}")


if __name__ == "__main__":
    main()
