"""Evaluation metrics for monthly demand forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_forecasting_metrics(
    actual: pd.Series,
    predicted: pd.Series,
) -> dict[str, float]:
    """Calculate MAE, RMSE and WAPE for forecast predictions."""

    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted values must have equal length.")

    if actual.empty:
        raise ValueError("Evaluation data cannot be empty.")

    actual_values = actual.to_numpy(dtype=float)
    predicted_values = predicted.to_numpy(dtype=float)

    if not np.isfinite(actual_values).all():
        raise ValueError("Actual values contain non-finite numbers.")

    if not np.isfinite(predicted_values).all():
        raise ValueError("Predicted values contain non-finite numbers.")

    if (actual_values < 0).any() or (predicted_values < 0).any():
        raise ValueError("Demand values cannot be negative.")

    absolute_errors = np.abs(actual_values - predicted_values)

    mae = float(np.mean(absolute_errors))
    rmse = float(np.sqrt(np.mean(np.square(actual_values - predicted_values))))

    total_actual_demand = float(np.sum(actual_values))

    wape = (
        float(np.sum(absolute_errors) / total_actual_demand * 100)
        if total_actual_demand > 0
        else float("nan")
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "WAPE": wape,
    }
