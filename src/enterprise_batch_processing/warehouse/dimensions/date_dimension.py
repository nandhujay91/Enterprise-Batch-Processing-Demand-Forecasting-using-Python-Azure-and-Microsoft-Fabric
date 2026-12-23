"""Build the date dimension for the Gold warehouse layer."""

import pandas as pd


class DateDimensionBuilder:
    """Generate a calendar dimension for the Gold warehouse layer."""

    OUTPUT_COLUMNS = [
        "date_key",
        "full_date",
        "day",
        "month",
        "month_name",
        "quarter",
        "year",
        "weekday",
    ]

    def build(
        self,
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
    ) -> pd.DataFrame:
        """Generate calendar records between two dates, inclusive."""

        # Validate and normalize the input dates.
        try:
            start = pd.Timestamp(start_date).normalize()
            end = pd.Timestamp(end_date).normalize()
        except (TypeError, ValueError) as exc:
            raise ValueError("Start date and end date must be valid dates.") from exc

        # Handle missing or invalid timestamp values.
        if pd.isna(start) or pd.isna(end):
            raise ValueError("Start date and end date must be valid dates.")

        # Validate the date range.
        if start > end:
            raise ValueError("Start date cannot be after end date.")

        # Generate all calendar dates, including both boundaries.
        dates = pd.date_range(
            start=start,
            end=end,
            freq="D",
        )

        dimension = pd.DataFrame({"full_date": dates})

        # Generate YYYYMMDD integer surrogate date keys.
        dimension["date_key"] = (
            dimension["full_date"].dt.strftime("%Y%m%d").astype("int64")
        )

        # Extract calendar attributes.
        dimension["day"] = dimension["full_date"].dt.day
        dimension["month"] = dimension["full_date"].dt.month
        dimension["month_name"] = dimension["full_date"].dt.month_name()
        dimension["quarter"] = dimension["full_date"].dt.quarter
        dimension["year"] = dimension["full_date"].dt.year
        dimension["weekday"] = dimension["full_date"].dt.day_name()

        return dimension[self.OUTPUT_COLUMNS]
