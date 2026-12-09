import numpy as np
from cloud_model.models import seasonal_naive

def test_seasonal_naive_regression_known_output():
    # Тұрақты тарихи қатарда маусымдық naive болжамы дәл сол мәнді беруі тиіс.
    history = np.full(200, 17.5)
    prediction = seasonal_naive(history, horizon=24, period=168)
    np.testing.assert_allclose(prediction, np.full(24, 17.5), rtol=0, atol=1e-12)
