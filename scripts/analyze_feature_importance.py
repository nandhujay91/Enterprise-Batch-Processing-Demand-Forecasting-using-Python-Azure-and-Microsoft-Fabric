"""Analyze feature importance for the final demand forecasting model."""

from pathlib import Path

import pandas as pd

from enterprise_batch_processing.forecasting.models import (
    RandomForestDemandForecaster,
)

DATA_DIR = Path("data/processed/forecasting")
REPORT_DIR = Path("reports/forecasting")

TRAIN_PATH = DATA_DIR / "train.parquet"
VALIDATION_PATH = DATA_DIR / "validation.parquet"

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


def load_training_data() -> pd.DataFrame:
    """Load training and validation data for final model training."""

    for path in [TRAIN_PATH, VALIDATION_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

    train = pd.read_parquet(TRAIN_PATH)
    validation = pd.read_parquet(VALIDATION_PATH)

    if train.empty or validation.empty:
        raise ValueError("Training and validation datasets cannot be empty.")

    return pd.concat(
        [train, validation],
        ignore_index=True,
    )


def main() -> None:
    """Train the final model and export feature importance."""

    training_data = load_training_data()

    print("\nFINAL MODEL FEATURE IMPORTANCE")
    print("=" * 65)

    print(f"Training rows: {len(training_data):,}")

    model = RandomForestDemandForecaster(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        training_data[FEATURE_COLUMNS],
        training_data[TARGET_COLUMN],
    )

    importance = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "importance": model.model.feature_importances_,
        }
    )

    importance = importance.sort_values(
        "importance",
        ascending=False,
    ).reset_index(drop=True)

    importance["importance_pct"] = importance["importance"] * 100

    importance["cumulative_importance_pct"] = importance["importance_pct"].cumsum()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = REPORT_DIR / "feature_importance.csv"

    importance.to_csv(output_path, index=False)

    print("\nFEATURE IMPORTANCE RANKING")
    print(
        importance.to_string(
            index=False,
            float_format="%.4f",
        )
    )

    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
