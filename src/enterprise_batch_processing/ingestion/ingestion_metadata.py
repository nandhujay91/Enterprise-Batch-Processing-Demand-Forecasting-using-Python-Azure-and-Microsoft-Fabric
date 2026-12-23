"""Metadata models for batch ingestion."""

from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class IngestionMetadata(BaseModel):
    """Capture audit information for an ingestion operation."""

    model_config = ConfigDict(frozen=True)

    source_file: str
    sheet_name: str
    ingestion_timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    row_count: int = Field(ge=0)
    column_count: int = Field(ge=0)
    status: str = "success"
    error_message: str | None = None

    @classmethod
    def create(
        cls,
        source_path: Path,
        sheet_name: str,
        row_count: int,
        column_count: int,
    ) -> "IngestionMetadata":
        """Create metadata for a successfully ingested worksheet."""
        return cls(
            source_file=source_path.name,
            sheet_name=sheet_name,
            row_count=row_count,
            column_count=column_count,
        )
