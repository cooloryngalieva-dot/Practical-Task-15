import numpy as np
import pytest
from cloud_model.models import seasonal_naive
from cloud_model.data import generate_synthetic_data

@pytest.mark.parametrize("horizon", [1, 24, 48])
def test_seasonal_naive_returns_requested_horizon(horizon):
    pred = seasonal_naive(np.arange(200), horizon=horizon, period=168)
    assert len(pred) == horizon

@pytest.mark.parametrize("days", [90, 100, 120])
def test_synthetic_data_length_matches_days(days):
    assert len(generate_synthetic_data(days, seed=42)) == days * 24
