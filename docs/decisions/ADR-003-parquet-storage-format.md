# ADR-003: Parquet Storage Format

## Status
Accepted

## Date
2026-12-23

## Context

The Online Retail II dataset is provided as an Excel workbook.

Excel is useful for source data inspection, but it is not an efficient format for repeated processing of large datasets.

The platform requires a storage format suitable for analytical processing, efficient data access and future integration with Microsoft Fabric.

## Decision

Apache Parquet will be the standard processed-data storage format for the Bronze, Silver and Gold layers.

The original Excel source file will remain unchanged in the Raw layer.

## Alternatives Considered

1. **CSV:** Simple and widely supported, but does not preserve column data types and can require more storage.
2. **Excel:** Convenient for manual inspection, but less suitable for scalable analytical processing.
3. **Parquet:** Columnar storage with schema and data type support, compression and efficient analytical reads.

## Consequences

### Positive
- Efficient column-based data access.
- Better support for analytical workloads.
- Data types and schema are preserved.
- Compression can reduce storage requirements.
- Compatible with Pandas, PyArrow and Microsoft Fabric.

### Trade-offs
- Less convenient for manual inspection.
- Requires compatible tools to read and inspect.
- Schema evolution must be managed carefully.

## Future Considerations

Parquet will be used for local processed datasets. The cloud implementation will use compatible Parquet-based storage in Microsoft Fabric OneLake where appropriate.
