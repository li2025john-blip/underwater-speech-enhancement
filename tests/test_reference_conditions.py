"""Channel-only (noise-free replay) and clean-target reference conditions for the results table."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocess import noise_free_from_pair  # noqa: E402


def pcm16(x):
    return np.round(x * 32768) / 32768


def test_noise_free_from_pair_recovers_y_from_two_snrs():
    # rx_s = g_s * (y + alpha_s * w), saved as PCM_16: two SNRs give y (shared w) up to rounding.
    rng = np.random.default_rng(0)
    y, w = 0.05 * rng.standard_normal((16000, 4)), 0.2 * rng.standard_normal((16000, 4))
    a10, a20 = 0.05, 0.05 / np.sqrt(10)
    rx10, rx20 = pcm16(0.9 * (y + a10 * w)), pcm16(1.0 * (y + a20 * w))
    est = noise_free_from_pair(rx10, a10, 0.9, rx20, a20, 1.0)
    err = 10 * np.log10(np.sum(y ** 2) / np.sum((est - y) ** 2))
    assert err > 55                         # PCM_16 rounding only (~ -100 dB per sample)


def test_noise_free_from_pair_rejects_equal_alphas():
    x = np.zeros((10, 4))
    with pytest.raises(ValueError):
        noise_free_from_pair(x, 0.1, 1.0, x, 0.1, 1.0)
