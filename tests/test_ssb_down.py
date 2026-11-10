"""Step 7 unit checks: SSB shift down (48 kHz passband, (N, M)) -> 16 kHz audio.

Hand-derived expectations: blue f_shift = 11150 Hz.
  passband tone at 11150 + 1000 = 12150 Hz -> 1000 Hz audio tone.
  passband tone at 11150 - 1000 = 10150 Hz (lower sideband, inside the channel band)
      -> must NOT appear at 1000 Hz (folding through real()).
  passband tone at 11150 + 5000 = 16150 Hz -> above the 3.8 kHz low-pass -> removed.
"""
import numpy as np
import pytest

from src.ssb import shift_down_to_audio, shift_up_for_channel, ssb_down

FS_PB, FS = 48000, 16000
F_SHIFT = 11150.0
CFG = {
    "audio": {"fs": FS},
    "clean_target": {"band_hz": [300, 3400]},
    "ssb": {"fs_passband_hz": FS_PB, "max_out_of_band_db": -40.0,
            "downconvert_lowpass_hz": 3800, "lowpass_order": 8},
}
BLUE = {"fc_hz": 13000.0, "band_lo_hz": 10558.59375, "band_hi_hz": 15441.40625}


def tone(f, fs=FS_PB, dur=1.0, amp=0.1):
    t = np.arange(int(dur * fs)) / fs
    return amp * np.cos(2 * np.pi * f * t)


def mid(x):
    n = x.shape[0]
    return x[n // 4: 3 * n // 4]


def power_db_at(x, fs, f):
    """Level (dB re input amplitude 0.1 tone) of the spectral peak near f."""
    xm = mid(x)
    spec = np.abs(np.fft.rfft(xm * np.hanning(len(xm)))) * 2 / np.sum(np.hanning(len(xm)))
    freqs = np.fft.rfftfreq(len(xm), 1 / fs)
    k = np.argmin(np.abs(freqs - f))
    return 20 * np.log10(spec[k - 3: k + 4].max() / 0.1 + 1e-30)


def down(r):
    return ssb_down(r, FS_PB, F_SHIFT, 3800, 8)


def test_upper_sideband_tone_maps_to_audio_tone():
    # Catches: exp(+j...) sign error (tone would land at 2*f_shift + 1000), wrong f_shift.
    y = down(tone(F_SHIFT + 1000))
    assert power_db_at(y, FS_PB, 1000) == pytest.approx(0, abs=0.5)


def test_lower_sideband_does_not_fold_into_speech_band():
    # Catches: spec-order "shift down, then low-pass" -- real() mirrors f_shift - 1000 onto +1000 Hz.
    y = down(tone(F_SHIFT - 1000))
    assert power_db_at(y, FS_PB, 1000) < -40


def test_above_lowpass_is_removed():
    # Catches: missing 3.8 kHz low-pass (16150 Hz passband -> 5000 Hz audio).
    y = down(tone(F_SHIFT + 5000))
    assert power_db_at(y, FS_PB, 5000) < -40


def test_hydrophones_processed_independently_along_time():
    # Catches: filtering / hilbert along the hydrophone axis instead of time.
    r0 = tone(F_SHIFT + 1000) + tone(F_SHIFT + 2500, amp=0.05)
    r = np.stack([r0, 2 * r0, -r0], axis=1)
    y = down(r)
    assert y.shape == r.shape
    np.testing.assert_allclose(y[:, 1], 2 * y[:, 0], atol=1e-12)
    np.testing.assert_allclose(y[:, 2], -y[:, 0], atol=1e-12)


def burst(fs=FS, dur=1.0):
    t = np.arange(int(dur * fs)) / fs
    x = sum(np.sin(2 * np.pi * f * t + f / 1000) for f in (500, 1300, 2100, 3100))
    return 0.03 * x * np.hanning(len(t))


def test_loopback_without_channel_recovers_signal():
    # Catches: carrier phase/time-origin mismatch between up and down (gives a Hilbert-rotated
    # waveform), level errors, resampling errors.
    x = burst()
    x_pb, f_shift = shift_up_for_channel(x, CFG, BLUE)
    y = shift_down_to_audio(x_pb[:, None], CFG, f_shift)
    assert y.shape == (len(x), 1)
    err = np.max(np.abs(mid(y[:, 0]) - mid(x))) / np.max(np.abs(x))
    assert err < 0.01


def test_shift_down_to_audio_output_rate():
    r = np.zeros((48000 * 2 + 3, 4))
    assert shift_down_to_audio(r, CFG, F_SHIFT).shape == (32001, 4)
