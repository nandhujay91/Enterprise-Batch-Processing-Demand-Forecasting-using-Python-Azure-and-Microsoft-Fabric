# ADR-001: Batch Processing Architecture

## Status
Accepted

## Date
2026-12-23

## Context

The project uses the Online Retail II dataset, which contains historical retail transactions.

The primary business objective is to process transaction data reliably, generate business-level aggregates and forecast future product demand.

The initial implementation does not require continuous event processing or real-time predictions.

## Decision

We will implement a batch-oriented data processing architecture.

The pipeline will process transaction data in scheduled or manually triggered batches through Raw, Bronze, Silver and Gold data layers.

Python will be used for local development. Microsoft Fabric Data Factory will be the target cloud orchestration service.

## Alternatives Considered

1. **Batch processing:** Suitable for historical transaction processing and scheduled demand forecasting.
2. **Real-time streaming:** Not required by the current business use case and would introduce unnecessary operational complexity.
3. **Hybrid processing:** Could be considered later if the business requires real-time transaction insights.

## Consequences

### Positive
- Simpler operational architecture.
- Reproducible processing runs.
- Easier data validation and reconciliation.
- Suitable for historical analytics and demand forecasting.
- Compatible with Microsoft Fabric orchestration.

### Trade-offs
- Results are not immediately available when new transactions arrive.
- Forecasts depend on the batch execution schedule.
- Processing latency depends on batch size and execution frequency.

## Future Considerations

A hybrid or streaming architecture may be evaluated if business requirements change to require near-real-time analytics.
