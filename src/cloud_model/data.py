from pathlib import Path
import numpy as np
import pandas as pd

def generate_synthetic_data(days: int = 120, seed: int = 42) -> pd.DataFrame:
    if days < 90:
        raise ValueError("Дерек ұзақтығы кемінде 90 күн болуы керек.")
    rng = np.random.default_rng(seed)
    n = days * 24
    idx = pd.date_range("2026-01-01", periods=n, freq="h")
    hour = idx.hour.to_numpy()
    dow = idx.dayofweek.to_numpy()
    daily = 18 * np.sin(2 * np.pi * hour / 24 - 1.0)
    weekly = 12 * np.where(dow < 5, 1.0, -0.45)
    trend = np.linspace(0, 8, n)
    noise = rng.normal(0, 3, n)
    demand = np.maximum(1, 100 + daily + weekly + trend + noise)
    return pd.DataFrame({"demand": demand}, index=idx)


def clean_data(frame: pd.DataFrame) -> pd.DataFrame:
    if "demand" not in frame.columns:
        raise ValueError("Кестеде 'demand' бағаны болуы керек.")
    result = frame.copy()
    if "timestamp" in result.columns:
        result["timestamp"] = pd.to_datetime(result["timestamp"], errors="coerce")
        result = result.dropna(subset=["timestamp"]).set_index("timestamp")
    if not isinstance(result.index, pd.DatetimeIndex):
        raise ValueError("Уақыт индексі DatetimeIndex болуы керек.")
    result["demand"] = pd.to_numeric(result["demand"], errors="coerce")
    result = result[~result.index.duplicated(keep="last")].sort_index()
    result = result.asfreq("h")
    result["demand"] = result["demand"].interpolate(method="time").ffill().bfill()
    if result["demand"].isna().any():
        raise ValueError("Сұраныс мәндерін тазалау мүмкін болмады.")
    return result[["demand"]]


def load_data(path: str = "cloud_demand.csv", seed: int = 42) -> pd.DataFrame:
    file = Path(path)
    if not file.exists():
        return generate_synthetic_data(120, seed)
    return clean_data(pd.read_csv(file))
