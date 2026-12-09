from cloud_model.data import generate_synthetic_data
from cloud_model.evaluation import rolling_origin_evaluation
from cloud_model.forecast import forecast_next_24h

def test_end_to_end_evaluation_produces_all_models_and_metrics():
    data = generate_synthetic_data(90, seed=42)
    result = rolling_origin_evaluation(data["demand"], initial_train=60*24)
    assert set(result["model"]) == {"Seasonal Naive", "Holt-Winters", "Gradient Boosting"}
    assert {"MAE", "RMSE", "MASE"}.issubset(result.columns)

def test_evaluation_to_selected_model_forecast():
    data = generate_synthetic_data(90, seed=42)
    metrics = rolling_origin_evaluation(data["demand"], initial_train=60*24)
    best = metrics.sort_values("MAE").iloc[0]["model"]
    forecast = forecast_next_24h(data["demand"], best)
    assert len(forecast) == 24
    assert forecast["forecast"].notna().all()
