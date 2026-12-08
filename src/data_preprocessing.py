from pathlib import Path
import pandas as pd

def load_sales_data(path, date_col="date", target_col="sales"):
    df = pd.read_csv(path)
    missing = {date_col, target_col} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=[date_col, target_col])
    if df.empty:
        raise ValueError("No valid date/sales rows found.")
    # Aggregate duplicate dates, sort chronologically and create a daily index.
    series = df.groupby(date_col)[target_col].sum().sort_index()
    series = series.asfreq("D")
    series = series.interpolate(method="time").ffill().bfill()
    series.name = target_col
    if len(series) < 60:
        raise ValueError("At least 60 daily observations are recommended.")
    return series

def chronological_split(series, test_size=0.2):
    split = max(1, int(len(series) * (1 - test_size)))
    return series.iloc[:split].copy(), series.iloc[split:].copy()
