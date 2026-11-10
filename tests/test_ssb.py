"""Step 5 unit checks: f_shift, resampling, SSB shift up, in-band assertion.

Hand-derived expectations:
  f_shift = fc - (300 + 3400)/2 = fc - 1850  -> 13000 Hz: 11150, 18000 Hz: 16150.
  Upper-sideband SSB of a 1 kHz tone with f_shift 11150 -> single tone at 12150 Hz,
  nothing at the lower image 11150 - 1000 = 10150 Hz.
  real(analytic(x) * e^{jwt}) has the same power as x (no factor 2).
"""
import numpy as np
import pytest

from src.channel import load_channel_table
from src.ssb import compute_f_shift, out_of_band_db, resample_to, shift_up_for_channel, ssb_up

FS_PB = 48000


def tone(f, fs, dur=1.0, amp=0.1):
    t = np.arange(int(dur * fs)) / fs
    return amp * np.sin(2 * np.pi * f * t)


def peak_freq(x, fs):
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return np.fft.rfftfreq(len(x), 1 / fs)[np.argmax(spec)], spec


def level_db_at(spec, x_len, fs, f):
    freqs = np.fft.rfftfreq(x_len, 1 / fs)
    k = np.argmin(np.abs(freqs - f))
    return 20 * np.log10(spec[k - 3: k + 4].max() / spec.max())


# --- compute_f_shift ----------------------------------------------------------

@pytest.mark.parametrize("fc, expected", [(13000.0, 11150.0), (18000.0, 16150.0), (6000.0, 4150.0)])
def test_f_shift_centers_speech_band_on_carrier(fc, expected):
    assert compute_f_shift(fc, [300, 3400]) == expected


# --- resample_to ---------------------------------------------------------------

def test_resample_16k_to_48k_keeps_tone_and_level():
    x = tone(1000, 16000)
    y = resample_to(x, 16000, 48000)
    assert len(y) == 48000
    f, _ = peak_freq(y, 48000)
    assert f == pytest.approx(1000, abs=1)
    mid = slice(4800, -4800)
    assert np.sqrt(np.mean(y[mid] ** 2)) == pytest.approx(0.1 / np.sqrt(2), rel=1e-3)


def test_resample_rejects_inexact_ratio():
    # Catches: silently approximating an irrational-looking ratio (timing drift vs the chirp).
    with pytest.raises(ValueError, match="ratio"):
        resample_to(np.zeros(100), 16000, 16000 * np.sqrt(2))


# --- ssb_up --------------------------------------------------------------------

def test_ssb_up_moves_tone_to_upper_sideband_only():
    # Catches: exp(-j...) (tone lands at 10150), or DSB cos-mixing (both 10150 and 12150).
    y = ssb_up(tone(1000, FS_PB), FS_PB, 11150.0)
    f, spec = peak_freq(y, FS_PB)
    assert f == pytest.approx(12150, abs=1)
    assert level_db_at(spec, len(y), FS_PB, 10150) < -60


def test_ssb_up_preserves_power():
    # Catches: a stray factor of 2 (as in replay's 2*real) or analytic-signal scaling errors.
    x = tone(1000, FS_PB)
    y = ssb_up(x, FS_PB, 11150.0)
    assert np.mean(y ** 2) == pytest.approx(np.mean(x ** 2), rel=1e-3)


def test_ssb_up_is_real_and_same_length():
    x = tone(1000, FS_PB, dur=0.3)
    y = ssb_up(x, FS_PB, 11150.0)
    assert np.isrealobj(y) and y.shape == x.shape


# --- out_of_band_db ------------------------------------------------------------

def test_out_of_band_db_inband_vs_outband():
    assert out_of_band_db(tone(1000, FS_PB), FS_PB, 500, 2000) < -60
    assert out_of_band_db(tone(3000, FS_PB), FS_PB, 500, 2000) > -1


# --- shift_up_for_channel ------------------------------------------------------

CFG = {
    "audio": {"fs": 16000},
    "clean_target": {"band_hz": [300, 3400]},
    "ssb": {"fs_passband_hz": FS_PB, "max_out_of_band_db": -40.0},
}
BLUE = {"fc_hz": 13000.0, "band_lo_hz": 10558.59375, "band_hi_hz": 15441.40625}


def inband_burst(fs=16000, dur=0.5):
    # 300-3400 Hz content with smooth edges (Hann-windowed sum of in-band tones).
    t = np.arange(int(dur * fs)) / fs
    x = sum(np.sin(2 * np.pi * f * t) for f in (500, 1500, 2500, 3200))
    return 0.03 * x * np.hanning(len(t))


def test_shift_up_for_channel_lands_inside_band():
    x_pb, f_shift = shift_up_for_channel(inband_burst(), CFG, BLUE)
    assert f_shift == 11150.0
    assert len(x_pb) == 3 * 8000
    assert out_of_band_db(x_pb, FS_PB, BLUE["band_lo_hz"], BLUE["band_hi_hz"]) < -40
    f, _ = peak_freq(x_pb, FS_PB)
    assert 11150 + 300 <= f <= 11150 + 3400


def test_shift_up_for_channel_asserts_nyquist():
    # 2*(11150 + 3400) = 29100 Hz > 24000 Hz -> must refuse.
    cfg = {**CFG, "ssb": {**CFG["ssb"], "fs_passband_hz": 24000}}
    with pytest.raises(ValueError, match="Nyquist"):
        shift_up_for_channel(inband_burst(), cfg, BLUE)


def test_shift_up_for_channel_asserts_in_band():
    # Channel band narrower than the shifted speech (12000-14000 vs 11450-14550) -> must refuse.
    narrow = {"fc_hz": 13000.0, "band_lo_hz": 12000.0, "band_hi_hz": 14000.0}
    with pytest.raises(ValueError, match="band"):
        shift_up_for_channel(inband_burst(), CFG, narrow)


# --- load_channel_table --------------------------------------------------------

def test_load_channel_table_parses_numeric_fields(tmp_path):
    p = tmp_path / "channels.csv"
    p.write_text(
        "channel,family,fc_hz,band_lo_hz,band_hi_hz,n_hydrophones,noise_files,usable\n"
        "blue_1,blue,13000.0,10558.59375,15441.40625,12,blue_noise,True\n"
        "pink_1,pink,6000.0,4000.0,8000.0,24,pink_noise_1;pink_noise_2,True\n"
    )
    t = load_channel_table(p)
    assert t["blue_1"]["fc_hz"] == 13000.0
    assert t["blue_1"]["band_lo_hz"] == 10558.59375
    assert t["pink_1"]["n_hydrophones"] == 24
    assert t["pink_1"]["noise_files"] == ["pink_noise_1", "pink_noise_2"]
    assert t["blue_1"]["usable"] is True
