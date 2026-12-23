# ADR-002: Medallion Data Architecture

## Status
Accepted

## Date
2026-12-23

## Context

The Online Retail II dataset contains historical retail transactions with missing values, duplicate records, returns and unusual pricing values.

A structured data architecture is required to preserve source data, apply controlled transformations and produce reliable business datasets.

## Decision

We will adopt a Medallion-style data architecture with Bronze, Silver and Gold layers.

### Bronze Layer
- Store ingested source records.
- Preserve source information.
- Add ingestion metadata where appropriate.
- Maintain traceability between source and processed data.

### Silver Layer
- Apply data quality validation.
- Standardize column names and data types.
- Handle duplicates and invalid records according to documented business rules.
- Preserve legitimate returns and cancellations rather than automatically discarding negative quantities.

### Gold Layer
- Produce business-ready aggregated datasets.
- Support sales and product performance analysis.
- Provide suitable inputs for demand forecasting and reporting.

## Alternatives Considered

1. A single flat dataset with all transformations applied together.
2. Separate staging and reporting tables without explicit data quality layers.
3. Medallion architecture with Bronze, Silver and Gold layers.

## Consequences

### Positive
- Clear separation of data processing responsibilities.
- Better traceability and data quality management.
- Easier debugging and reconciliation.
- Reusable analytics-ready datasets.
- Compatible with Microsoft Fabric Lakehouse architecture.

### Trade-offs
- Requires additional storage.
- Introduces multiple processing stages.
- Requires consistent data contracts between layers.

## Future Considerations

The cloud implementation will map the logical layers to Microsoft Fabric Lakehouse and OneLake storage structures.
