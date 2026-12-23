"""Compare forecasting models across product volatility segments."""

from pathlib import Path

import numpy as np
import pandas as pd

from enterprise_batch_processing.forecasting.baselines import (
    CrostonSBAForecaster,
    NaiveForecaster,
    SeasonalNaiveForecaster,
)
from enterprise_batch_processing.forecasting.evaluation import (
    calculate_forecasting_metrics,
)
from enterprise_batch_processing.forecasting.models import (
    RandomForestDemandForecaster,
)

GOLD_PATH = Path("data/gold/forecasting_dataset.parquet")
DATA_DIR = Path("data/processed/forecasting")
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

VOLATILITY_LABELS = [
    "Low volatility",
    "Medium volatility",
    "High volatility",
    "Very high volatility",
]


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load historical, training and validation datasets."""

    required_paths = [
        GOLD_PATH,
        DATA_DIR / "train.parquet",
        DATA_DIR / "validation.parquet",
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(f"Required dataset not found: {path}")

    history = pd.read_parquet(GOLD_PATH)
    train = pd.read_parquet(DATA_DIR / "train.parquet")
    validation = pd.read_parquet(DATA_DIR / "validation.parquet")

    if history.empty or train.empty or validation.empty:
        raise ValueError("Forecasting datasets cannot be empty.")

    history["month_start"] = pd.to_datetime(history["month_start"])

    return history, train, validation


def calculate_volatility_segments(
    training_history: pd.DataFrame,
) -> pd.DataFrame:
    """Assign product volatility segments using training data only."""

    product_stats = (
        training_history.groupby("product_key")[TARGET_COLUMN]
        .agg(
            average_demand="mean",
            demand_std="std",
        )
        .reset_index()
    )

    product_stats["cv"] = product_stats["demand_std"] / product_stats["average_demand"]

    product_stats["cv"] = product_stats["cv"].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    if product_stats["cv"].isna().any():
        raise ValueError(
            "Some products have undefined volatility. "
            "Review zero-demand or insufficient-history products."
        )

    if product_stats["cv"].nunique() < 4:
        raise ValueError("Insufficient unique volatility values for four segments.")

    product_stats["volatility_segment"] = pd.qcut(
        product_stats["cv"],
        q=4,
        labels=VOLATILITY_LABELS,
        duplicates="drop",
    )

    return product_stats[["product_key", "cv", "volatility_segment"]]


def main() -> None:
    """Train and compare forecasting models by volatility segment."""

    history, train, validation = load_data()

    training_history = history.loc[
        history["month_start"] < pd.Timestamp("2011-07-01")
    ].copy()

    if training_history.empty:
        raise ValueError("Training history cannot be empty.")

    volatility_segments = calculate_volatility_segments(training_history)

    validation = validation.merge(
        volatility_segments,
        on="product_key",
        how="left",
        validate="many_to_one",
    )

    if validation["volatility_segment"].isna().any():
        raise ValueError("Some validation products have no volatility segment.")

    print("Training Random Forest...")

    random_forest = RandomForestDemandForecaster(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    random_forest.fit(
        train[FEATURE_COLUMNS],
        train[TARGET_COLUMN],
    )

    predictions: dict[str, np.ndarray] = {
        "Random Forest": random_forest.predict(validation[FEATURE_COLUMNS])
    }

    print("Training baseline models...")

    baseline_models = {
        "Naive": NaiveForecaster(),
        "Seasonal Naive": SeasonalNaiveForecaster(),
        "Croston SBA": CrostonSBAForecaster(),
    }

    baseline_validation = validation.drop(columns=["cv", "volatility_segment"])

    for model_name, model in baseline_models.items():
        model.fit(training_history)

        baseline_predictions = model.predict(baseline_validation)

        predictions[model_name] = baseline_predictions["forecast"].to_numpy()

    results = []

    for model_name, predicted_values in predictions.items():
        if len(predicted_values) != len(validation):
            raise ValueError(f"Prediction count mismatch for {model_name}.")

        evaluation_data = validation[
            [
                "product_key",
                "volatility_segment",
                TARGET_COLUMN,
            ]
        ].copy()

        evaluation_data["predicted"] = predicted_values

        for segment_name, segment_data in evaluation_data.groupby(
            "volatility_segment",
            observed=True,
        ):
            metrics = calculate_forecasting_metrics(
                segment_data[TARGET_COLUMN],
                segment_data["predicted"],
            )

            results.append(
                {
                    "volatility_segment": str(segment_name),
                    "model": model_name,
                    "product_count": segment_data["product_key"].nunique(),
                    **metrics,
                }
            )

    results_data = pd.DataFrame(results)

    results_data = results_data.sort_values(
        ["volatility_segment", "WAPE"],
        ascending=[True, True],
    ).reset_index(drop=True)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = REPORT_DIR / "model_comparison_by_volatility.csv"

    results_data.to_csv(output_path, index=False)

    print("\nMODEL PERFORMANCE BY VOLATILITY SEGMENT")
    print("=" * 95)

    print(
        results_data.to_string(
            index=False,
            float_format="%.2f",
        )
    )

    print("\nBEST MODEL PER VOLATILITY SEGMENT")
    print("=" * 65)

    best_models = results_data.loc[
        results_data.groupby("volatility_segment")["WAPE"].idxmin()
    ]

    print(
        best_models[
            [
                "volatility_segment",
                "model",
                "WAPE",
                "MAE",
                "RMSE",
            ]
        ].to_string(
            index=False,
            float_format="%.2f",
        )
    )

    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
