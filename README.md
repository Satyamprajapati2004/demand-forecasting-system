# End-to-End Demand Forecasting System

A runnable time-series forecasting project comparing a seasonal-naive baseline, ARIMA, Prophet, XGBoost and LSTM, with a Streamlit dashboard, optional MLflow tracking and Docker support.

> The repository includes a reproducible synthetic retail-sales dataset generator so the project runs immediately. Replace the generated CSV with your own real sales data before presenting results as real-world findings. No performance numbers are pre-filled or fabricated.

## Quick start (Windows PowerShell)

```powershell
cd demand-forecasting-system
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts\generate_sample_data.py
streamlit run app\streamlit_app.py
```

For the full model comparison:

```powershell
python -m src.run_pipeline --data data\raw\sales.csv --date-col date --target-col sales --horizon 30
```

Optional models are imported only if their packages are installed. Install all listed requirements for ARIMA, Prophet, XGBoost and LSTM support.

## Data format

CSV with at least:
- `date`: daily date
- `sales`: numeric demand/sales

Optional columns such as `store_id`, `item_id`, `category`, `price`, and `promo` can be retained for extensions. The baseline pipeline currently forecasts one aggregated daily series.

## Outputs

- `reports/metrics.csv`: holdout RMSE, MAE and MAPE
- `reports/forecast.csv`: holdout predictions and future forecast
- `models/`: serialized fitted model artifacts (where supported)
- `mlruns/`: MLflow local tracking store (when enabled)

## Methodology

1. Parse dates, aggregate duplicate dates and fill missing calendar dates.
2. Use chronological train/test split (never random shuffle).
3. Compare against a seasonal-naive baseline.
4. Build lag, rolling mean/std, calendar and trend features for XGBoost.
5. Fit ARIMA, Prophet and an LSTM sequence model when dependencies are available.
6. Evaluate only on the held-out tail using RMSE, MAE and MAPE. MAPE excludes zero actuals.
7. Refit the selected available model on all observations and generate future forecasts.

## Notes

- This is a portfolio project scaffold, not a validated production forecasting service.
- Model performance depends on data quality, history length and demand patterns.
- LSTM can be slow on CPU. For a first run, use `--models baseline,xgboost,arima,prophet,lstm` and reduce epochs in `src/config.py` if needed.
- Prophet installation may require a compatible Python version. If installation fails, use Python 3.11 or 3.12 in a fresh virtual environment.
- MLflow is optional and disabled unless `--mlflow` is passed.
