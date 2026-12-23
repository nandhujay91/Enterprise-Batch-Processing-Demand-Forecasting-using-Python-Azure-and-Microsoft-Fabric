"""Identify products contributing most to forecasting errors."""

from pathlib import Path

import pandas as pd

INPUT_PATH = Path("reports/forecasting/product_level_forecasting_errors.csv")

OUTPUT_PATH = Path("reports/forecasting/top_error_contributors.csv")


def main() -> None:
    """Rank products by contribution to total absolute error."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Product error report not found: {INPUT_PATH}")

    data = pd.read_csv(INPUT_PATH)

    total_error = data["total_absolute_error"].sum()

    if total_error <= 0:
        raise ValueError("Total absolute error must be positive.")

    data = data.sort_values(
        "total_absolute_error",
        ascending=False,
    ).reset_index(drop=True)

    data["error_contribution_pct"] = data["total_absolute_error"] / total_error * 100

    data["cumulative_error_contribution_pct"] = data["error_contribution_pct"].cumsum()

    top_10 = data.head(10)

    top_10_contribution = top_10["error_contribution_pct"].sum()

    top_50_contribution = data.head(50)["error_contribution_pct"].sum()

    top_100_contribution = data.head(100)["error_contribution_pct"].sum()

    print("\nTOP FORECASTING ERROR CONTRIBUTORS")
    print("=" * 90)

    print(
        top_10[
            [
                "product_key",
                "actual_demand",
                "predicted_demand",
                "total_absolute_error",
                "error_contribution_pct",
                "cumulative_error_contribution_pct",
            ]
        ].to_string(index=False)
    )

    print("\nERROR CONCENTRATION")
    print("=" * 55)

    print(f"Top 10 products:  {top_10_contribution:.2f}%")
    print(f"Top 50 products:  {top_50_contribution:.2f}%")
    print(f"Top 100 products: {top_100_contribution:.2f}%")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    data.to_csv(OUTPUT_PATH, index=False)

    print(f"\nReport saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
