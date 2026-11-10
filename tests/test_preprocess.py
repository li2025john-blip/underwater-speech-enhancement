"""Step 3 unit checks: clean target = band-pass 300-3400 Hz (zero-phase) + RMS normalize.

Expected values are hand-derived (literals), not computed with the code under test.
"""
import numpy as np
import pytest
import soundfile as sf

from src.preprocess import band_limit, clean_target, rms_normalize

FS = 16000
BAND = (300, 3400)
ORDER = 8


def tone(f, dur=1.0, fs=FS, amp=0.5):
    t = np.arange(int(dur * fs)) / fs
    return amp * np.sin(2 * np.pi * f * t)


def mid(x):
    """Central half of a signal (avoid filter edge transients)."""
    n = len(x)
    return x[n // 4: 3 * n // 4]


def rms(x):
    return np.sqrt(np.mean(x ** 2))


# --- band_limit -------------------------------------------------------------

def test_band_limit_passes_inband_tone_unchanged():
    # Catches: wrong band edges / wrong btype (e.g. bandstop) / causal filter (phase shift).
    x = tone(1000)
    y = band_limit(x, FS, BAND, ORDER)
    assert np.max(np.abs(mid(y) - mid(x))) < 0.01 * 0.5


@pytest.mark.parametrize("f", [100, 6000])
def test_band_limit_rejects_out_of_band_tone(f):
    # Catches: low-pass only (100 Hz leaks) or high-pass only (6 kHz leaks).
    x = tone(f)
    y = band_limit(x, FS, BAND, ORDER)
    atten_db = 20 * np.log10(rms(mid(y)) / rms(mid(x)))
    assert atten_db < -40


def test_band_limit_is_zero_phase():
    # Catches: sosfilt instead of sosfiltfilt -> group delay shifts an in-band pulse.
    x = np.zeros(FS)
    t = (np.arange(FS) - FS // 2) / FS
    x = np.exp(-(t / 0.002) ** 2) * np.cos(2 * np.pi * 1500 * t)  # 1.5 kHz Gaussian burst
    y = band_limit(x, FS, BAND, ORDER)
    assert np.argmax(np.abs(y)) == FS // 2


def test_band_limit_preserves_length():
    x = tone(1000, dur=0.37)
    assert band_limit(x, FS, BAND, ORDER).shape == x.shape


# --- rms_normalize ----------------------------------------------------------

def test_rms_normalize_hits_target_dbfs():
    # -25 dBFS -> RMS = 10**(-25/20) = 0.0562341325 (amplitude dB, not power dB).
    y = rms_normalize(tone(1000, amp=0.9), -25.0)
    assert rms(y) == pytest.approx(0.0562341325, rel=1e-6)


def test_rms_normalize_rejects_silence():
    with pytest.raises(ValueError):
        rms_normalize(np.zeros(1000), -25.0)


# --- clean_target (config-driven, from file) ---------------------------------

CFG = {
    "audio": {"fs": FS},
    "clean_target": {"band_hz": list(BAND), "filter_order": ORDER, "target_rms_dbfs": -25.0},
}


def test_clean_target_from_file(tmp_path):
    # In-band 1 kHz + out-of-band 100 Hz -> output is the 1 kHz part only, at -25 dBFS.
    x = tone(1000, amp=0.3) + tone(100, amp=0.3)
    p = tmp_path / "u.flac"
    sf.write(p, x, FS, subtype="PCM_16")
    y = clean_target(p, CFG)
    assert y.shape == x.shape
    assert rms(y) == pytest.approx(0.0562341325, rel=1e-4)
    spec = np.abs(np.fft.rfft(mid(y)))
    freqs = np.fft.rfftfreq(len(mid(y)), 1 / FS)
    assert freqs[np.argmax(spec)] == pytest.approx(1000, abs=2)
    p100 = spec[np.argmin(np.abs(freqs - 100))]
    assert 20 * np.log10(p100 / spec.max()) < -40


def test_clean_target_rejects_wrong_sample_rate(tmp_path):
    p = tmp_path / "u.flac"
    sf.write(p, tone(1000, fs=8000), 8000, subtype="PCM_16")
    with pytest.raises(ValueError, match="sample rate"):
        clean_target(p, CFG)


def test_clean_target_rejects_clipping(tmp_path):
    # Impulsive signal: RMS -25 dBFS forces peak > 1.0 -> would clip in PCM_16 FLAC.
    x = np.zeros(FS)
    x[FS // 2] = 0.9
    x += tone(1000, amp=1e-4)
    p = tmp_path / "u.flac"
    sf.write(p, x, FS, subtype="PCM_16")
    with pytest.raises(ValueError, match="clip"):
        clean_target(p, CFG)
