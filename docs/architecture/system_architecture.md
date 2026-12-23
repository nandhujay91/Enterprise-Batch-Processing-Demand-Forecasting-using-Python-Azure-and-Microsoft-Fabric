# Enterprise Batch Processing and Demand Forecasting Platform

## 1. Project Overview

This project implements an enterprise-oriented batch data processing platform using the Online Retail II dataset.

The platform processes historical retail transactions through a structured data pipeline, produces analytics-ready datasets and develops demand forecasting models.

The architecture is designed for local development first, followed by integration with Microsoft Azure and Microsoft Fabric.

## 2. Business Objectives

- Process large volumes of historical retail transactions.
- Validate data quality and identify invalid records.
- Maintain traceability across data processing stages.
- Build analytics-ready datasets for business reporting.
- Forecast product demand using machine learning.
- Support scalable cloud-based execution and monitoring.

## 3. High-Level Architecture

### Data Source
Online Retail II Excel dataset.

### Local Development Data Layers
- **Raw:** Original source files.
- **Bronze:** Ingested data preserved with ingestion metadata.
- **Silver:** Validated, standardized and cleaned transaction data.
- **Gold:** Aggregated business datasets for analytics and forecasting.

### Processing Components
- Batch ingestion
- Data validation and profiling
- Data transformation
- Feature engineering
- Demand forecasting
- Pipeline monitoring and logging

### Cloud Architecture
- Azure Blob Storage for source-file storage.
- Azure Key Vault for secrets management.
- Microsoft Fabric OneLake and Lakehouse for cloud data storage.
- Microsoft Fabric Data Factory for pipeline orchestration.
- Microsoft Fabric Warehouse for SQL analytics.
- Power BI for business reporting.

## 4. Data Processing Flow

1. Read the source Excel dataset.
2. Ingest records through the batch ingestion module.
3. Preserve source data in the Bronze layer.
4. Validate and standardize records.
5. Produce cleaned Silver datasets.
6. Aggregate business metrics into Gold datasets.
7. Generate forecasting features.
8. Train and evaluate demand forecasting models.
9. Publish analytics and forecasting outputs.
10. Monitor pipeline execution and data quality.

## 5. Technology Stack

| Area | Technology |
|---|---|
| Language | Python 3.11 |
| Dependency management | uv |
| Data processing | Pandas, NumPy, PyArrow |
| Data validation | Pydantic and custom validation |
| Machine learning | Scikit-learn, XGBoost |
| Experiment tracking | MLflow |
| Cloud storage | Azure Blob Storage |
| Cloud security | Azure Key Vault |
| Data platform | Microsoft Fabric |
| Orchestration | Fabric Data Factory |
| Analytics | Fabric Warehouse, SQL |
| Reporting | Power BI |
| Code quality | Ruff, mypy |
| Testing | Pytest |
| Version control | Git |

## 6. Deployment Strategy

Development will be completed and tested locally first.

The cloud implementation will then integrate Azure storage and security services with Microsoft Fabric for ingestion, transformation, orchestration and analytics.

Local folders represent development data layers; the production cloud implementation will use the appropriate OneLake and Fabric storage structures.

## 7. Engineering Principles

- Modular and reusable Python components.
- Separation of ingestion, validation and transformation.
- Data quality checks at processing boundaries.
- Reproducible batch execution.
- Environment-based configuration.
- Secure handling of credentials.
- Automated testing and code quality checks.
- Observability and operational traceability.
- Cloud-ready architecture.
