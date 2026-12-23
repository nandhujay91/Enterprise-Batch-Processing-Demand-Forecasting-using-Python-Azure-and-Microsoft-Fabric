"""Evaluate whether demand momentum improves Random Forest forecasting."""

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
OUTPUT_PATH = REPORT_DIR / "demand_momentum_experiment.csv"

TARGET_COLUMN = "monthly_units_sold"

BASE_FEATURES = [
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

MOMENTUM_FEATURE = "demand_momentum_3m"


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load prepared training and validation datasets."""

    train_path = DATA_DIR / "train.parquet"
    validation_path = DATA_DIR / "validation.parquet"

    if not train_path.exists() or not validation_path.exists():
        raise FileNotFoundError("Training or validation dataset is missing.")

    train_data = pd.read_parquet(train_path)
    validation_data = pd.read_parquet(validation_path)

    if train_data.empty or validation_data.empty:
        raise ValueError("Training and validation datasets cannot be empty.")

    required_columns = BASE_FEATURES + [TARGET_COLUMN]

    for name, data in [
        ("Training", train_data),
        ("Validation", validation_data),
    ]:
        missing = set(required_columns).difference(data.columns)

        if missing:
            raise ValueError(f"{name} dataset is missing columns: {sorted(missing)}")

    return train_data, validation_data


def add_momentum_feature(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate demand momentum using historical rolling averages."""

    result = data.copy()

    previous_3m_average = 2 * result["rolling_mean_6"] - result["rolling_mean_3"]

    result[MOMENTUM_FEATURE] = result["rolling_mean_3"] - previous_3m_average

    return result


def train_and_evaluate(
    model_name: str,
    train_data: pd.DataFrame,
    validation_data: pd.DataFrame,
    feature_columns: list[str],
) -> dict[str, float | str]:
    """Train Random Forest and evaluate validation performance."""

    model = RandomForestDemandForecaster(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        train_data[feature_columns],
        train_data[TARGET_COLUMN],
    )

    predictions = model.predict(validation_data[feature_columns])

    metrics = calculate_forecasting_metrics(
        validation_data[TARGET_COLUMN],
        pd.Series(predictions),
    )

    return {
        "experiment": model_name,
        "feature_count": len(feature_columns),
        **metrics,
    }


def main() -> None:
    """Compare baseline and momentum-enhanced Random Forest models."""

    print("\nLoading forecasting datasets...")

    train_data, validation_data = load_datasets()

    print(f"Training rows: {len(train_data):,}")
    print(f"Validation rows: {len(validation_data):,}")

    print("\nExperiment 1: Original Random Forest")

    baseline_result = train_and_evaluate(
        "Original Random Forest",
        train_data,
        validation_data,
        BASE_FEATURES,
    )

    print("\nExperiment 2: Random Forest with demand momentum")

    train_with_momentum = add_momentum_feature(train_data)
    validation_with_momentum = add_momentum_feature(validation_data)

    momentum_features = BASE_FEATURES + [MOMENTUM_FEATURE]

    momentum_result = train_and_evaluate(
        "Random Forest + Demand Momentum",
        train_with_momentum,
        validation_with_momentum,
        momentum_features,
    )

    results = pd.DataFrame([baseline_result, momentum_result])

    results = results.sort_values("WAPE").reset_index(drop=True)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)

    print("\nDEMAND MOMENTUM EXPERIMENT RESULTS")
    print("=" * 90)
    print(results.round(4).to_string(index=False))

    print("\nWAPE improvement:")
    improvement = baseline_result["WAPE"] - momentum_result["WAPE"]
    print(f"{improvement:.4f} percentage points")

    print(f"\nReport saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
