"""
ISL467E Term Project: medical waste forecast for Istanbul and Odayeri capacity
Şevval Elif Kurnaz, Zeynep Özyürek
"""

import numpy as np
import pandas as pd
import streamlit as st
from statsmodels.tsa.arima.model import ARIMA

TRAIN_END = 2019
TEST_YEARS = [2020, 2022, 2023, 2024, 2025]  # 2021 is interpolated, so it is not tested


@st.cache_data
def load_data():
    yearly = pd.read_excel("medical_waste_clean.xlsx", sheet_name="yearly", index_col="year")
    forecast = pd.read_excel("forecast_2026_2035.xlsx", index_col="year")
    return yearly["model_t"], forecast


def last_observation(series, h):
    """Repeat the last known value for h years."""
    return np.repeat(series.iloc[-1], h)


def gm11(series, h):
    """GM(1,1) grey forecasting model."""
    x0 = series.values
    n = len(x0)
    x1 = x0.cumsum()
    z1 = (x1[1:] + x1[:-1]) / 2
    B = np.column_stack([-z1, np.ones(n - 1)])
    a, b = np.linalg.lstsq(B, x0[1:], rcond=None)[0]
    k = np.arange(n + h)
    x1_hat = (x0[0] - b / a) * np.exp(-a * k) + b / a
    return np.diff(x1_hat)[-h:]


def arima(series, h):
    """ARIMA(0,1,0) with a constant yearly increase."""
    return ARIMA(series.values, order=(0, 1, 0), trend="t").fit().forecast(h)


MODELS = {"Last observation": last_observation, "GM(1,1)": gm11, "ARIMA(0,1,0)": arima}


def model_errors(series):
    """Train the models on 2004-2019 and return their 2020-2025 errors."""
    train = series.loc[:TRAIN_END]
    actual = series.loc[TEST_YEARS]
    h = series.index[-1] - TRAIN_END

    errors = {}
    for name, model in MODELS.items():
        predicted = pd.Series(model(train, h), index=range(TRAIN_END + 1, TRAIN_END + 1 + h))
        error = (actual - predicted.loc[TEST_YEARS]).abs()
        errors[name] = {
            "MAE (t)": error.mean(),
            "RMSE (t)": np.sqrt((error ** 2).mean()),
            "MAPE (%)": (error / actual).mean() * 100,
        }
    return pd.DataFrame(errors).T


def show_capacity(name, demand, capacity):
    """Show the first year in which demand exceeds capacity, and the shortfall."""
    over = demand[demand > capacity]
    if over.empty:
        st.success(f"**{name}**  \nEnough for 10 years")
    else:
        st.error(f"**{name}**  \n{over.index[0]}: short by {over.iloc[0] - capacity:.0f} t")


series, forecast = load_data()

st.title("Istanbul Medical Waste Forecast")

with st.sidebar:
    st.header("Assumptions")
    increase = st.number_input("Yearly increase (t)", value=float(series.diff().mean()), step=100.0, format="%.0f")
    burn_share = st.slider("Incineration share (%)", 5, 40, 25) / 100
    days = st.slider("Operating days", 250, 365, 365)
    incineration = st.number_input("Incineration capacity (t/day)", value=24)
    sterilisation = st.number_input("Sterilisation capacity (t/day)", value=144)

demand = pd.Series(series.iloc[-1] + increase * np.arange(1, 11), index=forecast.index)

st.subheader("Odayeri capacity")
left, middle, right = st.columns(3)
with left:
    show_capacity("Total", demand, (incineration + sterilisation) * days)
with middle:
    show_capacity("Incineration", demand * burn_share, incineration * days)
with right:
    show_capacity("Sterilisation", demand * (1 - burn_share), sterilisation * days)

st.subheader("Yearly waste (t)")
chart = pd.DataFrame({
    "Actual": series,
    "Forecast": demand,
    "90% lower limit": forecast["lower_90"],
    "90% upper limit": forecast["upper_90"],
})
chart.index = chart.index.astype(str)
st.line_chart(chart, color=["#3B2A6B", "#8E7CC3", "#D3C7EC", "#D3C7EC"])

st.subheader("Model errors")
st.table(model_errors(series).style.format("{:.1f}"))
