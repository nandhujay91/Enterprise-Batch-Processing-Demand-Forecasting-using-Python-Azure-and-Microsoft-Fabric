"""Compare forecasting models across product demand segments."""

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


def classify_demand(history: pd.DataFrame) -> pd.DataFrame:
    """Assign demand segments using training-period information."""

    stats = (
        history.groupby("product_key")
        .agg(
            average_monthly_demand=(TARGET_COLUMN, "mean"),
            zero_month_share=(
                TARGET_COLUMN,
                lambda values: (values == 0).mean(),
            ),
        )
        .reset_index()
    )

    stats["demand_segment"] = "Regular"

    intermittent = stats["zero_month_share"] >= 0.5
    stats.loc[intermittent, "demand_segment"] = "Intermittent"

    regular = stats.loc[~intermittent].copy()

    if not regular.empty:
        number_of_groups = min(
            3,
            regular["average_monthly_demand"].nunique(),
        )

        if number_of_groups > 1:
            labels = ["Low", "Medium", "High"][-number_of_groups:]

            volume_segments = pd.qcut(
                regular["average_monthly_demand"],
                q=number_of_groups,
                labels=labels,
                duplicates="drop",
            )

            stats.loc[regular.index, "demand_segment"] = volume_segments.astype(str)

    return stats


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load historical, training and validation data."""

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

    return history, train, validation


def calculate_segment_metrics(
    actual: pd.Series,
    predicted: pd.Series,
) -> dict[str, float]:
    """Calculate forecasting metrics for one demand segment."""

    return calculate_forecasting_metrics(actual, predicted)


def main() -> None:
    """Train and compare models by product demand segment."""

    history, train, validation = load_data()

    history["month_start"] = pd.to_datetime(history["month_start"])

    training_history = history.loc[
        history["month_start"] < pd.Timestamp("2011-07-01")
    ].copy()

    if training_history.empty:
        raise ValueError("Training history cannot be empty.")

    segments = classify_demand(training_history)

    validation = validation.merge(
        segments[["product_key", "demand_segment"]],
        on="product_key",
        how="left",
        validate="many_to_one",
    )

    if validation["demand_segment"].isna().any():
        raise ValueError("Some validation products have no demand segment.")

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

    baseline_validation = validation.drop(columns=["demand_segment"])

    for model_name, model in baseline_models.items():
        model.fit(training_history)

        baseline_predictions = model.predict(baseline_validation)

        predictions[model_name] = baseline_predictions["forecast"].to_numpy()

    results = []

    for model_name, predicted_values in predictions.items():
        evaluation_data = validation[
            ["product_key", "demand_segment", TARGET_COLUMN]
        ].copy()

        evaluation_data["predicted"] = predicted_values

        for segment_name, segment_data in evaluation_data.groupby("demand_segment"):
            metrics = calculate_segment_metrics(
                segment_data[TARGET_COLUMN],
                segment_data["predicted"],
            )

            results.append(
                {
                    "demand_segment": segment_name,
                    "model": model_name,
                    "product_count": segment_data["product_key"].nunique(),
                    **metrics,
                }
            )

    results_data = pd.DataFrame(results)

    results_data = results_data.sort_values(
        ["demand_segment", "WAPE"],
        ascending=[True, True],
    ).reset_index(drop=True)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = REPORT_DIR / "model_comparison_by_segment.csv"

    results_data.to_csv(output_path, index=False)

    print("\nMODEL PERFORMANCE BY DEMAND SEGMENT")
    print("=" * 90)

    print(
        results_data.to_string(
            index=False,
            float_format="%.2f",
        )
    )

    print("\nBEST MODEL PER SEGMENT")
    print("=" * 55)

    best_models = results_data.loc[
        results_data.groupby("demand_segment")["WAPE"].idxmin()
    ]

    print(
        best_models[["demand_segment", "model", "WAPE", "MAE", "RMSE"]].to_string(
            index=False,
            float_format="%.2f",
        )
    )

    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
