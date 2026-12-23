
# Data Flow Architecture

## End-to-End Batch Processing Flow

```mermaid
flowchart TD
    A["Online Retail II Excel Dataset"] --> B["Batch Ingestion"]
    B --> C["Bronze Layer<br/>Raw ingested records"]
    C --> D["Data Validation"]
    D --> E["Silver Layer<br/>Cleaned and standardized data"]
    E --> F["Gold Layer<br/>Business-ready aggregates"]
    F --> G["Feature Engineering"]
    G --> H["Demand Forecasting"]
    H --> I["Forecast Evaluation"]
    I --> J["Forecast Outputs"]
    F --> K["SQL Analytics"]
    J --> L["Power BI Reporting"]
    K --> L
    M["Monitoring and Logging"] -.-> B
    M -.-> D
    M -.-> H
```

## Layer Responsibilities

| Layer | Responsibility |
|---|---|
| Raw | Preserve original source data |
| Bronze | Store ingested records with traceability |
| Silver | Validate and standardize transactions |
| Gold | Produce business aggregates |
| Forecasting | Predict future product demand |
| Reporting | Present business insights |

## Cloud Target

The cloud implementation will map these processing stages to Azure storage and Microsoft Fabric Lakehouse, Data Factory, Warehouse and Power BI services.
