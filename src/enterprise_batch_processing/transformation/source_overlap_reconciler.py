"""Reconcile overlapping transaction records across source datasets."""

import pandas as pd


class SourceOverlapReconciler:
    """Reconcile exact overlaps while preserving legitimate repetitions."""

    def reconcile(
        self,
        primary: pd.DataFrame,
        secondary: pd.DataFrame,
    ) -> pd.DataFrame:
        """Remove cross-source overlaps while preserving source repetitions."""

        if list(primary.columns) != list(secondary.columns):
            raise ValueError(
                "Both datasets must have identical columns in the same order."
            )

        if primary.empty:
            return secondary.copy().reset_index(drop=True)

        if secondary.empty:
            return primary.copy().reset_index(drop=True)

        reserved_columns = {
            "__reconciler_row_position",
            "__reconciler_occurrence",
            "__reconciler_primary_count",
        }

        if reserved_columns.intersection(primary.columns):
            raise ValueError(
                "Input dataset contains reserved reconciliation column names."
            )

        columns = list(primary.columns)

        # Count each distinct transaction in the primary dataset.
        primary_counts = (
            primary.groupby(
                columns,
                dropna=False,
                sort=False,
            )
            .size()
            .rename("__reconciler_primary_count")
            .reset_index()
        )

        # Assign an occurrence number to each repeated transaction
        # in the secondary dataset.
        secondary_work = secondary.copy()

        secondary_work["__reconciler_row_position"] = range(len(secondary_work))

        secondary_work["__reconciler_occurrence"] = (
            secondary.groupby(
                columns,
                dropna=False,
                sort=False,
            )
            .cumcount()
            .to_numpy()
        )

        # Match secondary transactions against primary occurrence counts.
        matched = secondary_work.merge(
            primary_counts,
            on=columns,
            how="left",
            sort=False,
        )

        primary_count = matched["__reconciler_primary_count"].fillna(0)

        # Remove only secondary occurrences already represented
        # by the primary dataset.
        keep_mask = matched["__reconciler_occurrence"] >= primary_count

        retained_positions = (
            matched.loc[
                keep_mask,
                "__reconciler_row_position",
            ]
            .sort_values()
            .to_numpy()
        )

        reconciled_secondary = secondary.iloc[retained_positions]

        # Preserve every primary row and append unmatched secondary rows.
        result = pd.concat(
            [primary, reconciled_secondary],
            ignore_index=True,
        )

        return result
