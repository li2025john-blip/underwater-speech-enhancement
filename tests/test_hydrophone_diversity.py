import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hydrophone_diversity import pair_correlations  # noqa: E402

FS = 16000


def _signal(seed, n=FS * 2):
    rng = np.random.default_rng(seed)
    return np.convolve(rng.standard_normal(n), np.hanning(9), mode="same")


def test_identical_channels_correlate_one():
    s = _signal(0)
    r0, rmax = pair_correlations(np.stack([s, s, -s, 2 * s], axis=1), FS, max_lag_ms=10.0)
    assert np.allclose(r0, 1.0) and np.allclose(rmax, 1.0)        # absolute value: polarity and gain ignored


def test_delayed_copy_low_at_zero_lag_but_one_after_alignment():
    s = _signal(1)
    d = np.roll(s, 80)                                            # 5 ms, inside the 10 ms search
    r0, rmax = pair_correlations(np.stack([s, d], axis=1), FS, max_lag_ms=10.0)
    assert r0[0] < 0.2 and rmax[0] > 0.95


def test_independent_channels_near_zero():
    r0, rmax = pair_correlations(np.stack([_signal(2), _signal(3)], axis=1), FS, max_lag_ms=10.0)
    assert r0[0] < 0.05 and rmax[0] < 0.1
