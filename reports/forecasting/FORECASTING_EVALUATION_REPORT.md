
# Demand Forecasting — Model Evaluation Report

## 1. Executive Summary

This evaluation assesses a Random Forest regression model developed to forecast monthly product demand using historical sales data.

The model was compared against three forecasting baselines:

- Naive Forecaster
- Seasonal Naive Forecaster
- Croston SBA Forecaster

Random Forest achieved the best validation performance, with a WAPE of 51.51%.

After model selection, the final Random Forest model was trained using the combined training and validation datasets and evaluated on the untouched test dataset.

**Final test results:**

| Metric | Result |
|---|---:|
| Training rows | 19,172 |
| Test rows | 6,819 |
| MAE | 83.23 |
| RMSE | 270.51 |
| WAPE | 51.63% |

The evaluation identified systematic aggregate underforecasting, particularly in high-volume demand and volatile product segments. Additional diagnostics revealed persistent underforecasting among products with growing historical demand.

## 2. Model Comparison — Validation Dataset

All four models were evaluated on the same validation dataset.

| Model | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| Random Forest | 61.69 | 185.74 | 51.51% |
| Naive | 70.29 | 203.21 | 58.69% |
| Croston SBA | 89.53 | 199.04 | 74.76% |
| Seasonal Naive | 116.25 | 337.29 | 97.07% |

### Findings

- Random Forest achieved the lowest MAE, RMSE and WAPE.
- It outperformed the Naive baseline by approximately 7.19 percentage points in WAPE.
- Seasonal Naive performed worst on this validation dataset.
- Random Forest was selected for final evaluation based on validation performance.

## 3. Final Test Performance

The selected Random Forest model was retrained using the combined training and validation datasets.

| Metric | Final test result |
|---|---:|
| MAE | 83.23 |
| RMSE | 270.51 |
| WAPE | 51.63% |
| Training rows | 19,172 |
| Test rows | 6,819 |

Validation WAPE was 51.51%, compared with final test WAPE of 51.63%.

The difference is approximately 0.12 percentage points, indicating similar aggregate WAPE across these evaluation periods.

## 4. Forecasting Bias Analysis

The final test evaluation showed:

- Actual demand: 1,099,400 units
- Predicted demand: 856,688.84 units
- Overall bias: -22.08%
- Underforecast products: 857
- Overforecast products: 1,416

The model underpredicted aggregate demand even though more individual products were classified as overforecast than underforecast.

This happens because aggregate bias is influenced by the magnitude of errors, not simply the number of products in each category.

## 5. Performance by Demand Level

Products were grouped into four demand levels using actual demand on the test dataset.

| Demand level | Actual demand | Predicted demand | MAE | WAPE | Bias |
|---|---:|---:|---:|---:|---:|
| Low | 78 | 24,099.06 | 14.09 | 30,796.96% | +30,796.22% |
| Medium | 13,876 | 42,671.35 | 18.31 | 224.95% | +207.52% |
| High | 103,294 | 129,540.19 | 40.21 | 66.33% | +25.41% |
| Very high | 982,152 | 660,378.25 | 260.31 | 45.19% | -32.76% |

### Findings

- Low- and medium-demand groups experienced substantial overforecasting.
- The high-demand group was also overforecast.
- The very-high-demand group was underforecast by approximately 32.76%.
- The very-high-demand group accounted for most of the actual sales volume.

The extremely high WAPE for low-demand products is influenced by the very small actual-demand denominator. Percentage-based metrics should therefore be interpreted carefully for this group.

**Note:** These demand-level groups were defined using actual test demand. This is a retrospective diagnostic, not a feature available when generating forecasts.

## 6. Performance by Demand Volatility

Products were divided into four volatility segments based on historical demand variability.

| Volatility segment | Products | MAE | RMSE | WAPE |
|---|---:|---:|---:|---:|
| Low | 569 | 156.73 | 392.10 | 41.15% |
| Medium | 568 | 69.28 | 216.69 | 59.31% |
| High | 568 | 58.03 | 212.28 | 72.09% |
| Very high | 568 | 48.77 | 216.34 | 73.48% |

### Findings

- Low-volatility products achieved the best WAPE.
- Forecasting accuracy generally deteriorated as volatility increased.
- Very-high-volatility products had the highest WAPE.
- MAE was largest in the low-volatility segment because this group contained substantially more demand volume.

This demonstrates why both absolute and demand-normalized metrics are important.

## 7. Monthly Forecasting Performance

| Month | Actual demand | Predicted demand | MAE | RMSE |
|---|---:|---:|---:|---:|
| September 2011 | 333,701 | 262,515.38 | 73.08 | 186.87 |
| October 2011 | 344,443 | 290,372.56 | 80.87 | 260.21 |
| November 2011 | 421,256 | 303,800.90 | 95.75 | 341.91 |

### Findings

- The model underforecast demand in all three test months.
- November had the highest MAE and RMSE.
- November also had the largest aggregate demand shortfall.
- This suggests that the model struggled to capture the increase in demand during the final test month.

## 8. Feature Importance

### Tree-based feature importance

The final Random Forest model showed the following leading features:

| Feature | Importance |
|---|---:|
| rolling_mean_3 | 32.43% |
| lag_1 | 20.39% |
| rolling_mean_6 | 19.03% |
| lag_12 | 12.93% |

The top four features represented approximately 84.78% of total tree-based feature importance.

### Permutation importance

The validation-model permutation analysis identified:

| Feature | Mean increase in validation MAE |
|---|---:|
| lag_1 | 51.06 |
| lag_2 | 40.69 |
| rolling_mean_3 | 33.79 |
| lag_12 | 10.95 |
| rolling_mean_6 | 9.12 |

These results indicate that recent historical demand contains important predictive information.

The two importance methods were calculated on models trained using different dataset sizes. Their rankings are useful diagnostic evidence, but their values should not be treated as a controlled direct comparison.

## 9. Demand Momentum Feature Experiment

A controlled experiment was conducted to determine whether an additional demand momentum feature could improve Random Forest forecasting performance.

### Experiment design

The demand momentum feature was calculated using historical rolling averages:

- Previous three-month average = (2 × rolling_mean_6) − rolling_mean_3
- Demand momentum = rolling_mean_3 − previous three-month average

A positive value indicates increasing recent demand, while a negative value indicates decreasing recent demand.

Two Random Forest configurations were evaluated:

1. Original model using 10 historical and calendar features.
2. Enhanced model using the same features plus the demand momentum feature.

Both models used identical training and validation datasets and the same Random Forest hyperparameters.

### Results

| Metric | Original Random Forest | Random Forest + Momentum |
|---|---:|---:|
| Feature count | 10 | 11 |
| MAE | 61.6875 | 62.0626 |
| RMSE | 185.7405 | 185.9948 |
| WAPE | 51.5080% | 51.8211% |

### Findings

- Adding demand momentum did not improve forecasting performance.
- Validation WAPE increased by 0.3132 percentage points.
- MAE and RMSE also increased slightly.
- Existing lag and rolling-average features may already capture much of the available historical demand trend information.

### Decision

The original 10-feature Random Forest was retained as the preferred model.

The additional momentum feature was rejected because it did not provide measurable predictive improvement on the validation dataset.

Experiment results are saved in `reports/forecasting/demand_momentum_experiment.csv`.

## 10. Monthly Forecast Bias by Historical Momentum

Products were classified using historical demand from March to August 2011, before the September–November 2011 test period.

The classification compared average demand during March–May with average demand during June–August.

A 20% threshold was used to identify growing and declining demand.

### Monthly forecast bias

| Demand segment | September bias | October bias | November bias |
|---|---:|---:|---:|
| Declining demand | -18.56% | -8.97% | -22.84% |
| Emerging demand | -18.29% | -49.01% | -12.83% |
| Growing demand | -23.16% | -22.24% | -33.15% |
| Stable demand | -21.62% | -11.97% | -26.62% |

### Findings

**Growing demand**

- Products with growing historical demand were consistently underforecast.
- Bias increased from -23.16% in September to -33.15% in November.
- This indicates difficulty capturing continued demand growth.

**Declining demand**

- October showed relatively better bias at -8.97%.
- Underforecasting increased again in November to -22.84%.
- The model did not consistently adjust its forecasts to declining historical demand.

**Stable demand**

- Stable-demand products were also underforecast in all three test months.
- November bias reached -26.62%.

**Emerging demand**

- This group contained only 27 products.
- October showed the largest underforecasting at -49.01%.
- Results should be interpreted cautiously because of the small product count.

### No historical demand

The 114 products classified as having no historical demand had almost zero actual demand during the test period.

Their percentage-based WAPE and bias values become misleading when actual demand is zero or extremely small. These products should therefore be evaluated separately.

### Conclusion

Historical momentum analysis indicates that the forecasting model struggles to capture changing demand patterns.

In particular, products with growing demand experience persistent underforecasting. This provides additional diagnostic evidence for investigating trend adaptation and forecast calibration.

The classification uses only pre-test historical demand, so the momentum segments do not use future test observations. However, the resulting analysis is still a retrospective test diagnostic, not evidence that adding a momentum feature would improve predictive performance.

Results are saved in:

`reports/forecasting/monthly_bias_by_historical_momentum.csv`

## 11. Model Limitations

The current forecasting implementation has several limitations:

1. Systematic underforecasting of aggregate demand on the final test dataset.
2. Poor percentage-based performance for very-low-volume products.
3. Reduced forecasting accuracy for volatile products.
4. Persistent underforecasting among products with growing historical demand.
5. Limited seasonal and external business information.
6. No prediction intervals or explicit uncertainty estimates.
7. No demonstrated production monitoring or automated retraining in this forecasting evaluation.

The evaluation uses historical data and should not be interpreted as evidence of production performance.

## 12. Improvement Opportunities

Potential next steps include:

- Investigate model bias and calibration for high-volume products.
- Evaluate alternative forecasting strategies for low-volume products.
- Investigate trend adaptation for products with growing historical demand.
- Experiment with additional seasonal and calendar features.
- Evaluate segment-specific model selection using a proper validation strategy.
- Tune Random Forest hyperparameters using chronological validation.
- Introduce prediction intervals or other uncertainty estimates.
- Establish monitoring for forecast error, bias and data drift.

Any model improvements should be selected using validation data and assessed once on an appropriately held-out test period.

## 13. Conclusion

Random Forest outperformed the three baseline forecasting methods on the validation dataset and achieved a final test WAPE of 51.63%.

The analysis showed that forecast performance varies considerably by demand volume and volatility. The model performs better in relative terms for low-volatility and very-high-volume segments, but systematic aggregate underforecasting remains an important limitation.

Historical momentum diagnostics further revealed persistent underforecasting among growing-demand products, particularly in November.

The demand momentum feature experiment did not improve validation performance, so the original 10-feature Random Forest remains the selected model.

The next development phase should focus on improving forecast bias, investigating segment-specific performance, evaluating trend adaptation and preparing the forecasting workflow for reliable operational execution.
