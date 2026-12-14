# Freight Rate Prediction Challenge

End-to-end machine learning pipeline for predicting truckload freight rates (`posted_rate`) across U.S. lanes, equipment types, and seasonal market regimes.

## Repository Structure

```text
├── data/
│   └── december_chart_inputs.csv   # Completed 31-day December 2025 lane forecast
├── src/
│   ├── features.py                 # Leak-free cleaning, spatial geometry & market feature pipeline
│   └── train.py                    # Temporal CV validation + multi-seed LightGBM/XGBoost ensemble
├── scorer_results/
│   └── candidate_december.png      # Generated December 2025 rate forecast chart
├── validation_predictions.csv      # Final 12,000 validation predictions (TE-000001..TE-012000)
├── score.py                        # Official validation & chart generation script
├── requirements.txt                # Python dependencies
└── README.md
```
