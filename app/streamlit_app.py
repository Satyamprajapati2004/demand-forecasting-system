from pathlib import Path
import sys
import pandas as pd
import streamlit as st
import plotly.express as px

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_preprocessing import load_sales_data
from src.models import fit_future_forecast
from src.run_pipeline import MODEL_FUNCTIONS
from src.data_preprocessing import chronological_split
from src.evaluate import calculate_metrics

st.set_page_config(page_title="Demand Forecasting", page_icon="📈", layout="wide")
st.title("📈 End-to-End Demand Forecasting")
st.caption("Explore historical demand, compare forecasting models and generate future predictions.")

uploaded = st.file_uploader("Upload sales CSV (requires date and sales columns)", type=["csv"])
default_path = ROOT / "data" / "raw" / "sales.csv"
if uploaded:
    data_path = ROOT / "data" / "raw" / "uploaded_sales.csv"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.write_bytes(uploaded.getvalue())
else:
    data_path = default_path

if not data_path.exists():
    st.warning("No dataset found. Run `python scripts/generate_sample_data.py` or upload a CSV.")
    st.stop()

date_col = st.sidebar.text_input("Date column", "date")
target_col = st.sidebar.text_input("Target column", "sales")
horizon = st.sidebar.slider("Forecast horizon (days)", 7, 90, 30)
model_name = st.sidebar.selectbox("Forecast model", ["baseline", "xgboost", "arima", "prophet", "lstm"])
try:
    series = load_sales_data(data_path, date_col, target_col)
except Exception as exc:
    st.error(str(exc))
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Daily observations", f"{len(series):,}")
c2.metric("Average daily demand", f"{series.mean():,.1f}")
c3.metric("Latest daily demand", f"{series.iloc[-1]:,.1f}")
st.subheader("Historical demand")
st.plotly_chart(px.line(series, title="Daily sales"), use_container_width=True)

if st.button("Run holdout evaluation"):
    train, test = chronological_split(series)
    try:
        pred = MODEL_FUNCTIONS[model_name](train, test)
        scores = calculate_metrics(test, pred)
        st.write(pd.DataFrame([{"model": model_name, **scores}]))
        chart = pd.DataFrame({"Actual": test, "Predicted": pred})
        st.plotly_chart(px.line(chart, title="Holdout: actual vs predicted"), use_container_width=True)
    except Exception as exc:
        st.error(f"Model could not run: {exc}")

if st.button("Generate future forecast"):
    try:
        forecast = fit_future_forecast(model_name, series, horizon)
        combined = pd.concat([series.tail(90).rename("Historical"), forecast.rename("Forecast")], axis=1)
        st.plotly_chart(px.line(combined, title=f"Next {horizon} days forecast"), use_container_width=True)
        st.dataframe(forecast.rename("Predicted sales").to_frame(), use_container_width=True)
        st.download_button("Download forecast CSV", forecast.rename("forecast").to_csv().encode(), "forecast.csv", "text/csv")
    except Exception as exc:
        st.error(f"Forecast failed: {exc}")
