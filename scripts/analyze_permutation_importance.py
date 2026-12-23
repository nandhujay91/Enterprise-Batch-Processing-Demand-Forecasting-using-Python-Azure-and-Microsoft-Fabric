"""Calculate permutation importance on the validation dataset."""

from pathlib import Path

import pandas as pd
from sklearn.inspection import permutation_importance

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


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load training and validation datasets."""

    for path in [TRAIN_PATH, VALIDATION_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

    train = pd.read_parquet(TRAIN_PATH)
    validation = pd.read_parquet(VALIDATION_PATH)

    if train.empty or validation.empty:
        raise ValueError("Datasets cannot be empty.")

    return train, validation


def main() -> None:
    """Calculate permutation importance using validation MAE."""

    train, validation = load_datasets()

    print("\nPERMUTATION FEATURE IMPORTANCE")
    print("=" * 65)

    print(f"Training rows: {len(train):,}")
    print(f"Validation rows: {len(validation):,}")

    model = RandomForestDemandForecaster(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        train[FEATURE_COLUMNS],
        train[TARGET_COLUMN],
    )

    print("\nCalculating permutation importance...")

    result = permutation_importance(
        model.model,
        validation[FEATURE_COLUMNS],
        validation[TARGET_COLUMN],
        scoring="neg_mean_absolute_error",
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
    )

    importance = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )

    importance = importance.sort_values(
        "importance_mean",
        ascending=False,
    ).reset_index(drop=True)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = REPORT_DIR / "permutation_importance.csv"

    importance.to_csv(output_path, index=False)

    print("\nPERMUTATION IMPORTANCE RANKING")
    print(
        importance.to_string(
            index=False,
            float_format="%.4f",
        )
    )

    print("\nInterpretation:")
    print(
        "A larger positive importance means shuffling the feature "
        "increased validation MAE more."
    )

    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
