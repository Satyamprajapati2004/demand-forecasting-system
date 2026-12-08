import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from .feature_engineering import make_features, recursive_xgb_forecast
from .config import SEASONAL_PERIOD, LSTM_LOOKBACK, LSTM_EPOCHS, LSTM_BATCH_SIZE

def seasonal_naive(train, test_index, period=SEASONAL_PERIOD):
    if len(train) < period:
        return pd.Series([float(train.iloc[-1])] * len(test_index), index=test_index)
    vals = list(train.astype(float))
    out = []
    for _ in test_index:
        pred = vals[-period]
        out.append(pred)
        vals.append(pred)
    return pd.Series(out, index=test_index)

def fit_predict_xgboost(train, test_index, future_horizon=0):
    try:
        from xgboost import XGBRegressor
        model = XGBRegressor(n_estimators=350, max_depth=5, learning_rate=0.035,
                             subsample=0.85, colsample_bytree=0.85,
                             objective="reg:squarederror", random_state=42)
    except ImportError:
        model = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, random_state=42)
    features = make_features(train)
    if features.empty:
        raise ValueError("Not enough history for lag features.")
    X, y = features.drop(columns="y"), features["y"]
    model.fit(X, y)
    # recursive evaluation so later test predictions do not use actual test values
    pred = recursive_xgb_forecast(model, train, len(test_index))
    return model, pred

def fit_predict_arima(train, test_index):
    from statsmodels.tsa.arima.model import ARIMA
    model = ARIMA(train, order=(2, 1, 2), seasonal_order=(1, 1, 1, 7)).fit()
    pred = model.forecast(steps=len(test_index))
    pred.index = test_index
    return model, pred.clip(lower=0)

def fit_predict_prophet(train, test_index):
    from prophet import Prophet
    frame = train.rename("y").rename_axis("ds").reset_index()
    model = Prophet(weekly_seasonality=True, yearly_seasonality=True, daily_seasonality=False)
    model.fit(frame)
    future = pd.DataFrame({"ds": test_index})
    pred = model.predict(future).set_index("ds")["yhat"]
    return model, pred.clip(lower=0).reindex(test_index)

def fit_predict_lstm(train, test_index):
    from sklearn.preprocessing import MinMaxScaler
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(train.to_numpy().reshape(-1, 1)).flatten()
    lookback = LSTM_LOOKBACK
    if len(scaled) <= lookback + 10:
        raise ValueError("Insufficient history for LSTM.")
    X, y = [], []
    for i in range(lookback, len(scaled)):
        X.append(scaled[i-lookback:i])
        y.append(scaled[i])
    X = np.asarray(X).reshape(-1, lookback, 1)
    y = np.asarray(y)
    model = Sequential([LSTM(48, input_shape=(lookback, 1), return_sequences=True),
                        Dropout(0.15), LSTM(24), Dense(1)])
    model.compile(optimizer="adam", loss="mse")
    model.fit(X, y, epochs=LSTM_EPOCHS, batch_size=LSTM_BATCH_SIZE, verbose=0)
    window = scaled[-lookback:].tolist()
    forecasts = []
    for _ in range(len(test_index)):
        x = np.asarray(window[-lookback:]).reshape(1, lookback, 1)
        value = float(model.predict(x, verbose=0)[0, 0])
        forecasts.append(value)
        window.append(value)
    values = scaler.inverse_transform(np.asarray(forecasts).reshape(-1, 1)).flatten()
    return model, pd.Series(np.maximum(values, 0), index=test_index)

def fit_future_forecast(name, series, horizon):
    future_index = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    if name == "baseline":
        return seasonal_naive(series, future_index)
    if name == "xgboost":
        model, _ = fit_predict_xgboost(series, pd.DatetimeIndex([]))
        return recursive_xgb_forecast(model, series, horizon)
    if name == "arima":
        from statsmodels.tsa.arima.model import ARIMA
        return ARIMA(series, order=(2,1,2), seasonal_order=(1,1,1,7)).fit().forecast(horizon).clip(lower=0).set_axis(future_index)
    if name == "prophet":
        from prophet import Prophet
        frame = series.rename("y").rename_axis("ds").reset_index()
        model = Prophet(weekly_seasonality=True, yearly_seasonality=True)
        model.fit(frame)
        return model.predict(pd.DataFrame({"ds": future_index})).set_index("ds")["yhat"].clip(lower=0)
    if name == "lstm":
        _, pred = fit_predict_lstm(series, future_index)
        return pred
    raise ValueError(f"Unknown model: {name}")
