import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from .features import make_lag_features

def seasonal_naive(train: np.ndarray, horizon: int = 24, period: int = 168) -> np.ndarray:
    values = np.asarray(train, dtype=float)
    if len(values) < period:
        raise ValueError("Seasonal-naive үшін кемінде бір маусымдық кезең қажет.")
    return np.resize(values[-period:], horizon)


def fit_holt_winters(train, horizon=24, period=168):
    values = np.asarray(train, dtype=float)
    model = ExponentialSmoothing(values, trend="add", seasonal="add",
                                 seasonal_periods=period,
                                 initialization_method="estimated")
    fitted = model.fit(optimized=True)
    return np.asarray(fitted.forecast(horizon), dtype=float)


def fit_gradient_boosting(train, horizon=24, lags=(1, 2, 3, 24, 48, 72, 168), seed=42):
    series = train if hasattr(train, "index") else __import__("pandas").Series(train)
    data = make_lag_features(series, lags)
    if len(data) < 10:
        raise ValueError("Gradient Boosting оқытуына дерек жеткіліксіз.")
    model = HistGradientBoostingRegressor(max_iter=180, learning_rate=0.06,
                                          random_state=seed)
    model.fit(data.drop(columns="y"), data["y"])
    history = list(np.asarray(series, dtype=float))
    predictions = []
    for _ in range(horizon):
        row = {f"lag_{lag}": history[-lag] for lag in lags}
        pred = float(model.predict(__import__("pandas").DataFrame([row]))[0])
        predictions.append(pred)
        history.append(pred)
    return np.asarray(predictions)
