# ADR-004: Local-First Development and Cloud Deployment

## Status
Accepted

## Date
2026-12-23

## Context

The project must demonstrate a working batch-processing pipeline while remaining suitable for enterprise cloud deployment.

Developing and testing core processing logic locally allows us to validate functionality before introducing cloud infrastructure and associated operational costs.

## Decision

We will follow a local-first, cloud-ready development strategy.

### Local Development
- Develop modular Python components.
- Use local data layers for pipeline development.
- Validate processing logic with automated tests.
- Use environment-based configuration.
- Maintain reproducible execution.

### Azure Integration
- Use Azure Blob Storage for source data storage where appropriate.
- Use Azure Key Vault for secrets.
- Integrate Azure monitoring services where required.

### Microsoft Fabric Integration
- Use OneLake and Fabric Lakehouse for cloud data storage.
- Use Fabric Data Factory for orchestration.
- Use Fabric Warehouse for SQL analytics.
- Integrate forecasting outputs with the reporting layer.

## Alternatives Considered

1. Build directly in the cloud from the beginning.
2. Build a local-only academic project.
3. Build and validate locally, then integrate with Azure and Fabric.

## Consequences

### Positive
- Lower initial infrastructure costs.
- Easier debugging and testing.
- Clear separation between business logic and infrastructure.
- Progressive cloud integration.
- Reproducible development workflow.

### Trade-offs
- Cloud-specific behavior must be tested separately.
- Some local components may require cloud adapters.
- Deployment introduces additional configuration and security requirements.

## Future Considerations

Cloud integration will be validated independently, including authentication, permissions, storage connectivity, orchestration and monitoring.
