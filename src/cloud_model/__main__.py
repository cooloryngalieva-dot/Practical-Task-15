from .data import load_data
from .evaluation import rolling_origin_evaluation
from .forecast import forecast_next_24h
from .config import HORIZON

def main():
    data = load_data()
    metrics = rolling_origin_evaluation(data["demand"])
    metrics.to_csv("metrics.csv", index=False)
    best = metrics.sort_values("MAE").iloc[0]["model"]
    forecast = forecast_next_24h(data["demand"], best, HORIZON)
    forecast.to_csv("forecast_next_24h.csv", index_label="timestamp")
    print("Модельдер метрикасы:")
    print(metrics.to_string(index=False))
    print(f"Таңдалған модель: {best}")
    print(forecast.to_string())

if __name__ == "__main__":
    main()
