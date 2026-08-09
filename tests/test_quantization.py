import numpy as np
import pytest
from src.extract_timing_baseline import compute_side_timing, quantization_tightness

def test_quantization_tightness_insufficient_samples():
    times = np.array([500.0, 1000.0])
    period, tightness = quantization_tightness(times)
    assert np.isnan(period)
    assert np.isnan(tightness)

def test_quantization_tightness_synthetic_clock():
    # Synthetic perfectly quantized times at 400ms intervals: 400, 800, 1200, 1600...
    times = np.arange(1, 20) * 400.0
    period, tightness = quantization_tightness(times, lo=300, hi=600)
    assert period == 400.0
    assert tightness < 0.05  # extremely low tightness for exact ticks

def test_compute_side_timing():
    states = [
        {"turn": "L", "type": "move", "time": 1000},
        {"turn": "D", "type": "move", "time": 2000},
        {"turn": "L", "type": "move", "time": 3000},
        {"turn": "D", "type": "roll", "time": 3500},
    ]
    res = compute_side_timing(states)
    assert "light" in res
    assert "dark" in res
    assert res["light"]["n_decisions"] == 2
    assert res["dark"]["n_decisions"] == 1
    assert res["dark"]["n_forced"] == 1
