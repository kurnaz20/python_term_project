"""Forecasting models and their test errors."""

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

TRAIN_END = 2019
TEST_YEARS = [2020, 2022, 2023, 2024, 2025]  # 2021 is interpolated, so it is not tested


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


def test_forecasts(series):
    """Train every model on 2004-2019 and forecast the years after it."""
    train = series.loc[:TRAIN_END]
    years = series.loc[TRAIN_END + 1:].index
    return pd.DataFrame({name: model(train, len(years)) for name, model in MODELS.items()}, index=years)


def model_errors(series):
    """Compare the test forecasts with the actual values."""
    actual = series.loc[TEST_YEARS]
    errors = test_forecasts(series).loc[TEST_YEARS].sub(actual, axis=0).abs()
    return pd.DataFrame({
        "MAE (t)": errors.mean(),
        "RMSE (t)": np.sqrt((errors ** 2).mean()),
        "MAPE (%)": errors.div(actual, axis=0).mean() * 100,
    })
