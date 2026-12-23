"""Prepare leakage-safe ML datasets for demand forecasting."""

from pathlib import Path

import pandas as pd

from enterprise_batch_processing.features.forecasting_split import (
    ForecastingDataSplitter,
)
from enterprise_batch_processing.forecasting.dataset import (
    ForecastingDatasetPreparer,
)
from enterprise_batch_processing.forecasting.features import (
    DemandFeatureEngineer,
)

INPUT_PATH = Path("data/gold/forecasting_dataset.parquet")
OUTPUT_DIR = Path("data/processed/forecasting")


def main() -> None:
    """Build, validate and save chronological ML datasets."""

    print("\nLoading forecasting dataset...")

    data = pd.read_parquet(INPUT_PATH)

    print(f"Input rows: {len(data):,}")
    print(f"Products: {data['product_key'].nunique():,}")

    print("\nGenerating demand features...")

    feature_engineer = DemandFeatureEngineer()
    featured_data = feature_engineer.transform(data)

    print(f"Feature-engineered rows: {len(featured_data):,}")

    print("\nCreating chronological splits...")

    splitter = ForecastingDataSplitter()
    splits = splitter.split(featured_data)

    print(f"Training rows before preparation: {len(splits.train):,}")
    print(f"Validation rows: {len(splits.validation):,}")
    print(f"Test rows: {len(splits.test):,}")

    print("\nPreparing ML datasets...")

    preparer = ForecastingDatasetPreparer()

    prepared = preparer.prepare(
        train=splits.train,
        validation=splits.validation,
        test=splits.test,
    )

    results = {
        "TRAIN": (
            prepared.X_train,
            prepared.y_train,
            prepared.train_identifiers,
        ),
        "VALIDATION": (
            prepared.X_validation,
            prepared.y_validation,
            prepared.validation_identifiers,
        ),
        "TEST": (
            prepared.X_test,
            prepared.y_test,
            prepared.test_identifiers,
        ),
    }

    print("\n" + "=" * 60)
    print("FORECASTING ML DATASET SUMMARY")
    print("=" * 60)

    for split_name, (features, target, identifiers) in results.items():
        print(f"\n{split_name}")
        print("-" * 40)
        print(f"Rows: {len(features):,}")
        print(f"Features: {len(features.columns)}")
        print(f"Target rows: {len(target):,}")
        print(f"Identifiers: {len(identifiers):,}")
        print(f"Missing feature values: {features.isna().sum().sum()}")
        print(f"Mean monthly demand: {target.mean():.2f}")
        print(f"Median monthly demand: {target.median():.2f}")

        print(
            "Date range: "
            f"{identifiers['month_start'].min().date()} "
            f"to {identifiers['month_start'].max().date()}"
        )

    print("\nSaving prepared datasets...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for split_name, (features, target, identifiers) in results.items():
        output_data = pd.concat(
            [
                identifiers.reset_index(drop=True),
                features.reset_index(drop=True),
                target.rename("monthly_units_sold").reset_index(drop=True),
            ],
            axis=1,
        )

        output_path = OUTPUT_DIR / f"{split_name.lower()}.parquet"

        output_data.to_parquet(output_path, index=False)

        print(f"Saved {split_name}: {output_path} ({len(output_data):,} rows)")

    print("\n" + "=" * 60)
    print("ML DATASET PREPARATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
