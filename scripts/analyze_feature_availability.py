
"""Analyze forecasting feature availability by chronological split."""

import pandas as pd

from enterprise_batch_processing.forecasting.features import (
    DemandFeatureEngineer,
)

DATA_PATH = "data/gold/forecasting_dataset.parquet"

FEATURE_COLUMNS = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_6",
    "lag_12",
    "rolling_mean_3",
    "rolling_mean_6",
    "rolling_std_3",
]


def main() -> None:
    """Analyze complete and incomplete feature records."""

    data = pd.read_parquet(DATA_PATH)

    featured_data = DemandFeatureEngineer().transform(data)

    featured_data["features_complete"] = (
        featured_data[FEATURE_COLUMNS].notna().all(axis=1)
    )

    periods = {
        "TRAIN": featured_data["month_start"] < "2011-07-01",
        "VALIDATION": (
            (featured_data["month_start"] >= "2011-07-01")
            & (featured_data["month_start"] < "2011-09-01")
        ),
        "TEST": (
            (featured_data["month_start"] >= "2011-09-01")
            & (featured_data["month_start"] < "2011-12-01")
        ),
    }

    print("\nFEATURE AVAILABILITY BY SPLIT")
    print("=" * 65)

    for split_name, mask in periods.items():
        split_data = featured_data.loc[mask]

        total = len(split_data)
        complete = int(split_data["features_complete"].sum())
        incomplete = total - complete

        percentage = complete / total * 100 if total else 0.0

        print(f"\n{split_name}")
        print(f"Total rows:      {total:,}")
        print(f"Complete rows:   {complete:,}")
        print(f"Incomplete rows: {incomplete:,}")
        print(f"Usable:          {percentage:.2f}%")

    print("\nAnalysis completed.")


if __name__ == "__main__":
    main()
