from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from data_engineering.lab10.main import add_noise, apply_gain


def test_noise_accepts_stereo_and_preserves_opposite_half():
    original = np.zeros((12, 2), dtype=float)
    result = add_noise(original, std_fs=.2)
    assert result["signal"].shape == original.shape
    np.testing.assert_array_equal(result["signal"][6:], original[6:])


def test_gain_respects_positive_pcm16_bound():
    original = np.array([.75, -.75, .25, -.25])
    result = apply_gain(original, factor=2)
    assert result["signal"].max() <= 32767 / 32768
    assert result["clipped_count"] == 2
    assert result["first_half_metrics"]["peak"] <= 1


def test_noise_second_half_records_out_of_range_and_preserves_first_half():
    original = np.array([0.1, -0.1, 0.99, -0.99])
    result = add_noise(original, std_fs=0.25, seed=7, first_half=False)
    np.testing.assert_array_equal(result["signal"][:2], original[:2])
    assert result["first_half_metrics"]["out_of_range"] == 0
    assert result["second_half_metrics"]["out_of_range"] == result["clipped_count"]
