import numpy as np
import pandas as pd
from .config import LAG_FEATURES, ROLLING_WINDOWS

def make_features(series):
    frame = pd.DataFrame({"y": series})
    for lag in LAG_FEATURES:
        frame[f"lag_{lag}"] = frame["y"].shift(lag)
    for window in ROLLING_WINDOWS:
        shifted = frame["y"].shift(1)
        frame[f"rolling_mean_{window}"] = shifted.rolling(window).mean()
        frame[f"rolling_std_{window}"] = shifted.rolling(window).std()
    idx = frame.index
    frame["dayofweek"] = idx.dayofweek
    frame["dayofmonth"] = idx.day
    frame["month"] = idx.month
    frame["quarter"] = idx.quarter
    frame["dayofyear"] = idx.dayofyear
    frame["weekofyear"] = idx.isocalendar().week.astype(int).to_numpy()
    return frame.dropna()

def recursive_xgb_forecast(model, history, horizon):
    values = history.astype(float).copy()
    future_dates = pd.date_range(values.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    predictions = []
    for date in future_dates:
        temp = values.copy()
        row = {}
        for lag in LAG_FEATURES:
            row[f"lag_{lag}"] = float(temp.iloc[-lag])
        for window in ROLLING_WINDOWS:
            row[f"rolling_mean_{window}"] = float(temp.iloc[-window:].mean())
            row[f"rolling_std_{window}"] = float(temp.iloc[-window:].std())
        row.update(dayofweek=date.dayofweek, dayofmonth=date.day, month=date.month,
                   quarter=date.quarter, dayofyear=date.dayofyear,
                   weekofyear=int(date.isocalendar().week))
        pred = max(0.0, float(model.predict(pd.DataFrame([row]))[0]))
        predictions.append(pred)
        values.loc[date] = pred
    return pd.Series(predictions, index=future_dates, name="forecast")
