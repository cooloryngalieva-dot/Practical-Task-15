import numpy as np
import pandas as pd
from .models import seasonal_naive, fit_holt_winters, fit_gradient_boosting
from .config import HORIZON, SEASONAL_PERIOD, LAGS, SEED

def forecast_next_24h(series: pd.Series, model_name: str, horizon=HORIZON):
    values = np.asarray(series, dtype=float)
    if model_name == "Seasonal Naive":
        prediction = seasonal_naive(values, horizon, SEASONAL_PERIOD)
    elif model_name == "Holt-Winters":
        prediction = fit_holt_winters(values, horizon, SEASONAL_PERIOD)
    elif model_name == "Gradient Boosting":
        prediction = fit_gradient_boosting(series, horizon, LAGS, SEED)
    else:
        raise ValueError(f"Белгісіз модель: {model_name}")
    index = pd.date_range(series.index[-1] + pd.Timedelta(hours=1), periods=horizon, freq="h")
    return pd.DataFrame({"forecast": prediction}, index=index)
