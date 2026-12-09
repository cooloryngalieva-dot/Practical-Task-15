import pandas as pd

def make_lag_features(series: pd.Series, lags=(1, 2, 3, 24, 48, 72, 168)):
    frame = pd.DataFrame({"y": series})
    for lag in lags:
        frame[f"lag_{lag}"] = series.shift(lag)
    return frame.dropna()
