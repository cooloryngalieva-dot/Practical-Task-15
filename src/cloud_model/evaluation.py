import numpy as np
import pandas as pd
from .config import HORIZON, STEP, INITIAL_TRAIN, SEASONAL_PERIOD, LAGS
from .models import seasonal_naive, fit_holt_winters, fit_gradient_boosting

def calculate_metrics(actual, predicted, insample, period=168):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    insample = np.asarray(insample, dtype=float)
    mae = float(np.mean(np.abs(actual - predicted)))
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    scale = np.mean(np.abs(insample[period:] - insample[:-period]))
    mase = float(mae / scale) if scale > 0 else float("inf")
    return {"MAE": mae, "RMSE": rmse, "MASE": mase}


def rolling_origin_evaluation(series: pd.Series, horizon=HORIZON, step=STEP,
                              initial_train=INITIAL_TRAIN, period=SEASONAL_PERIOD,
                              lags=LAGS, seed=42):
    values = np.asarray(series, dtype=float)
    if len(values) < initial_train + horizon:
        raise ValueError("Rolling-origin бағалауына дерек жеткіліксіз.")
    records = []
    for start in range(initial_train, len(values) - horizon + 1, step):
        train, actual = values[:start], values[start:start + horizon]
        forecasts = {
            "Seasonal Naive": seasonal_naive(train, horizon, period),
            "Holt-Winters": fit_holt_winters(train, horizon, period),
            "Gradient Boosting": fit_gradient_boosting(train, horizon, lags, seed)
        }
        for name, pred in forecasts.items():
            records.append({"model": name, **calculate_metrics(actual, pred, train, period)})
    return pd.DataFrame(records).groupby("model", as_index=False)[["MAE", "RMSE", "MASE"]].mean()
