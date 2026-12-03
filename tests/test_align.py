"""Step 8 unit checks: chirp alignment, crop, noise-only gap.

Hand-derived layout (16 kHz): chirp 8000 samples, gap 4000, so speech starts at lag + 12000.
"""
import numpy as np
import pytest
from scipy.signal import hilbert

from src.preprocess import align_and_crop, chirp_lag, make_chirp

FS = 16000
CFG = {
    "audio": {"fs": FS},
    "clean_target": {"band_hz": [300, 3400], "filter_order": 8, "target_rms_dbfs": -30.0},
    "chirp": {"f0_hz": 300, "f1_hz": 3400, "duration_s": 0.5, "gap_s": 0.25, "taper_fraction": 0.1},
    "alignment": {"min_corr_peak": 0.5, "max_lag_s": 0.2, "reference_hydrophone": 0,
                  "gap_guard_s": 0.06},
}
CHIRP = make_chirp(CFG)


def place(n, items):
    x = np.zeros(n)
    for start, sig in items:
        x[start:start + len(sig)] += sig
    return x


def test_lag_of_delayed_chirp():
    rx = place(30000, [(137, CHIRP)])
    lag, peak = chirp_lag(rx, CHIRP, max_lag=3200)
    assert lag == 137
    assert peak == pytest.approx(1.0, abs=1e-3)


def test_lag_is_phase_invariant():
    # Catches: real-valued correlation. A 90-degree carrier rotation turns the chirp into its
    # Hilbert transform, whose real correlation with the chirp is ~0 at the true lag.
    rotated = np.imag(hilbert(CHIRP))
    rx = place(30000, [(50, rotated)])
    lag, peak = chirp_lag(rx, CHIRP, max_lag=3200)
    assert abs(lag - 50) <= 1
    assert peak > 0.95


def test_peak_is_scale_invariant():
    rx = place(30000, [(10, 0.01 * CHIRP)])
    assert chirp_lag(rx, CHIRP, max_lag=3200)[1] == pytest.approx(1.0, abs=1e-3)


def test_search_limited_to_max_lag():
    # A louder chirp beyond max_lag (e.g. speech that happens to correlate) must be ignored.
    rx = place(40000, [(100, 0.2 * CHIRP), (5000, CHIRP)])
    assert chirp_lag(rx, CHIRP, max_lag=3200)[0] == 100


def test_noise_has_low_peak():
    rx = np.random.default_rng(0).standard_normal(30000)
    assert chirp_lag(rx, CHIRP, max_lag=3200)[1] < 0.2


def test_align_uses_reference_hydrophone_and_crops_all_identically():
    # Catches: correlating the wrong hydrophone / averaging, or cropping channels differently.
    n_clean = 16000
    rng = np.random.default_rng(1)
    speech = rng.standard_normal(n_clean) * 0.03
    col0 = place(40000, [(10, CHIRP), (10 + 12000, speech)])
    col1 = place(40000, [(300, CHIRP), (300 + 12000, speech)])
    rx = np.stack([col0, col1, 2 * col1], axis=1)   # majority (and energy) at lag 300
    out = align_and_crop(rx, CHIRP, n_clean, CFG)
    assert out["lag"] == 10
    assert out["speech_start"] == 12010
    assert out["rx"].shape == (n_clean, 3)
    np.testing.assert_array_equal(out["rx"], rx[12010:12010 + n_clean])
    np.testing.assert_array_equal(out["rx"][:, 0], speech)
    assert not out["fail"] and not out["truncated"]


def test_gap_segment_after_guard():
    # gap = rx[lag + 8000 + 960 : lag + 12000]  (guard 0.06 s = 960 samples)
    rx = np.arange(40000, dtype=float)[:, None] * np.ones((1, 2))
    rx[5:5 + 8000, :] += CHIRP[:, None] * 1e6   # dominant chirp at lag 5
    out = align_and_crop(rx, CHIRP, 1000, CFG)
    assert out["lag"] == 5
    np.testing.assert_array_equal(out["gap"], rx[5 + 8000 + 960: 5 + 12000])


def test_chirp_segment_from_lag_through_guard_tiles_with_gap():
    # P0: saved chirp = rx[lag : lag + 8000 + 960], all channels; it ends where the gap starts
    rx = np.arange(40000, dtype=float)[:, None] * np.ones((1, 2))
    rx[5:5 + 8000, :] += CHIRP[:, None] * 1e6
    out = align_and_crop(rx, CHIRP, 1000, CFG)
    np.testing.assert_array_equal(out["chirp"], rx[5: 5 + 8000 + 960])
    np.testing.assert_array_equal(np.concatenate([out["chirp"], out["gap"]]), rx[5: out["speech_start"]])


def test_failure_flag_below_threshold():
    rx = np.random.default_rng(2).standard_normal((40000, 2))
    out = align_and_crop(rx, CHIRP, 16000, CFG)
    assert out["fail"]
    assert out["corr_peak"] < 0.5


def test_crop_past_end_is_zero_padded_and_flagged():
    rx = place(20000, [(0, CHIRP)])[:, None]
    out = align_and_crop(rx, CHIRP, 16000, CFG)   # speech would need rx[12000:28000]
    assert out["rx"].shape == (16000, 1)
    assert out["truncated"]
    assert np.all(out["rx"][8000:] == 0)
