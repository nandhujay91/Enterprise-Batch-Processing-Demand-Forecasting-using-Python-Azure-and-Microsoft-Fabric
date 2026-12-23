from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Central application configuration."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application configuration
    app_name: str = "enterprise-batch-processing"
    environment: str = "development"
    log_level: str = "INFO"

    # Data directories
    data_dir: Path = PROJECT_ROOT / "data"
    raw_data_dir: Path = data_dir / "raw"
    bronze_data_dir: Path = data_dir / "bronze"
    silver_data_dir: Path = data_dir / "silver"
    gold_data_dir: Path = data_dir / "gold"

    # Reporting and artifacts
    reports_dir: Path = PROJECT_ROOT / "reports"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"

    # PostgreSQL configuration
    postgres_host: str = "localhost"
    postgres_port: int = 5433
    postgres_db: str = "enterprise_analytics"
    postgres_user: str = "postgres"
    postgres_password: str = ""


settings = Settings()
