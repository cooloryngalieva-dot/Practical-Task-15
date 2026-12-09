import numpy as np
import pandas as pd
import pytest
from cloud_model.data import generate_synthetic_data, clean_data
from cloud_model.features import make_lag_features
from cloud_model.models import seasonal_naive
from cloud_model.evaluation import calculate_metrics
from cloud_model.forecast import forecast_next_24h

def test_generate_synthetic_data_has_hourly_index():
    data = generate_synthetic_data(90, 7)
    assert len(data) == 90 * 24
    assert data.index.freqstr == "h"

def test_generate_synthetic_data_is_reproducible():
    pd.testing.assert_frame_equal(generate_synthetic_data(90, 9),
                                  generate_synthetic_data(90, 9))

def test_clean_data_sorts_and_fills_missing():
    raw = pd.DataFrame({"timestamp": ["2026-01-01 01:00", "2026-01-01 00:00"],
                        "demand": [3, 1]})
    cleaned = clean_data(raw)
    assert cleaned.index.is_monotonic_increasing
    assert len(cleaned) == 2
    assert cleaned["demand"].notna().all()

def test_lag_features_drop_rows_with_missing_lags():
    result = make_lag_features(pd.Series(range(200)), lags=(1, 24))
    assert len(result) == 176
    assert {"lag_1", "lag_24"}.issubset(result.columns)

def test_seasonal_naive_repeats_last_season():
    train = np.arange(200, dtype=float)
    pred = seasonal_naive(train, horizon=24, period=168)
    np.testing.assert_array_equal(pred, train[-168:][:24])

def test_metrics_perfect_prediction_is_zero():
    train = np.arange(200, dtype=float) + np.sin(np.arange(200))
    actual = np.array([1., 2., 3.])
    metrics = calculate_metrics(actual, actual, train, period=24)
    assert metrics["MAE"] == 0
    assert metrics["RMSE"] == 0
    assert metrics["MASE"] == 0
