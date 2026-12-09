from hypothesis import given, strategies as st
import numpy as np
from cloud_model.models import seasonal_naive

@given(
    values=st.lists(st.floats(min_value=-1000, max_value=1000,
                              allow_nan=False, allow_infinity=False),
                    min_size=168, max_size=400),
    horizon=st.integers(min_value=1, max_value=100)
)
def test_seasonal_naive_invariant_output_is_last_season_values(values, horizon):
    # Инвариант: болжамдағы әр мән соңғы 168 сағаттық маусымнан алынады.
    prediction = seasonal_naive(np.asarray(values), horizon, period=168)
    last_season = set(np.asarray(values[-168:], dtype=float).tolist())
    assert len(prediction) == horizon
    assert all(float(value) in last_season for value in prediction)
