import argparse
from pathlib import Path
import pandas as pd
from .data_preprocessing import load_sales_data, chronological_split
from .models import (seasonal_naive, fit_predict_xgboost, fit_predict_arima,
                     fit_predict_prophet, fit_predict_lstm, fit_future_forecast)
from .evaluate import calculate_metrics

MODEL_FUNCTIONS = {
    "baseline": lambda train, test: seasonal_naive(train, test.index),
    "xgboost": lambda train, test: fit_predict_xgboost(train, test.index)[1],
    "arima": lambda train, test: fit_predict_arima(train, test.index)[1],
    "prophet": lambda train, test: fit_predict_prophet(train, test.index)[1],
    "lstm": lambda train, test: fit_predict_lstm(train, test.index)[1],
}

def run(data, date_col, target_col, horizon, model_names, use_mlflow=False):
    series = load_sales_data(data, date_col, target_col)
    train, test = chronological_split(series)
    metrics, predictions = [], pd.DataFrame({"actual": test})
    for name in model_names:
        try:
            pred = MODEL_FUNCTIONS[name](train, test).reindex(test.index)
            predictions[name] = pred
            row = {"model": name, **calculate_metrics(test, pred)}
            metrics.append(row)
            print(f"{name}: RMSE={row['rmse']:.3f}, MAE={row['mae']:.3f}, MAPE={row['mape']:.2f}%")
            if use_mlflow:
                import mlflow
                with mlflow.start_run(run_name=name):
                    mlflow.log_params({"model": name, "horizon": horizon, "test_size": 0.2})
                    mlflow.log_metrics({k: v for k, v in row.items() if k != "model" and pd.notna(v)})
        except Exception as exc:
            print(f"[SKIPPED] {name}: {exc}")
    if not metrics:
        raise RuntimeError("All models failed. Check dependencies and dataset.")
    metrics_df = pd.DataFrame(metrics).sort_values("rmse")
    best_name = metrics_df.iloc[0]["model"]
    future = fit_future_forecast(best_name, series, horizon)
    Path("reports").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    metrics_df.to_csv("reports/metrics.csv", index=False)
    predictions.to_csv("reports/holdout_predictions.csv", index_label="date")
    future.rename("forecast").to_csv("reports/forecast.csv", index_label="date")
    print(f"Best holdout model: {best_name}")
    print("Saved reports/metrics.csv, reports/holdout_predictions.csv, reports/forecast.csv")
    return metrics_df, predictions, future

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/sales.csv")
    parser.add_argument("--date-col", default="date")
    parser.add_argument("--target-col", default="sales")
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--models", default="baseline,xgboost,arima,prophet,lstm")
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()
    run(args.data, args.date_col, args.target_col, args.horizon,
        [m.strip() for m in args.models.split(",") if m.strip()], args.mlflow)

if __name__ == "__main__":
    main()
