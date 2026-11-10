"""Step 4 unit checks: fixed chirp + gap prepended to the clean target.

Expected values are hand-derived literals:
  fs=16000, chirp 300->3400 Hz linear over 0.5 s => f(t) = 300 + 6200 t,
  8000 chirp samples, 0.25 s gap = 4000 samples, speech starts at sample 12000.
  RMS -30 dBFS => 10**(-30/20) = 0.0316227766.
"""
import numpy as np
import pytest
from scipy.signal import hilbert

from src.preprocess import assemble_tx, ensure_chirp_file, make_chirp

FS = 16000
CFG = {
    "audio": {"fs": FS},
    "clean_target": {"band_hz": [300, 3400], "filter_order": 8, "target_rms_dbfs": -30.0},
    "chirp": {"f0_hz": 300, "f1_hz": 3400, "duration_s": 0.5, "gap_s": 0.25,
              "taper_fraction": 0.1},
}


def test_chirp_length():
    assert make_chirp(CFG).shape == (8000,)


@pytest.mark.parametrize("t, f_expected", [(0.125, 1075.0), (0.25, 1850.0), (0.375, 2625.0)])
def test_chirp_is_linear_300_to_3400(t, f_expected):
    # Catches: wrong f0/f1, wrong duration, or logarithmic sweep (log gives 1010 Hz at 0.25 s).
    c = make_chirp(CFG)
    phase = np.unwrap(np.angle(hilbert(c)))
    f_inst = np.diff(phase) * FS / (2 * np.pi)
    i = int(t * FS)
    assert np.median(f_inst[i - 40: i + 40]) == pytest.approx(f_expected, abs=10)


def test_chirp_rms_matches_clean_target():
    # Catches: RMS computed before taper, or power-dB conversion.
    c = make_chirp(CFG)
    assert np.sqrt(np.mean(c ** 2)) == pytest.approx(0.0316227766, rel=1e-6)


def test_chirp_edges_tapered_to_zero():
    # Catches: missing taper -> clicks at chirp start/end.
    c = make_chirp(CFG)
    assert abs(c[0]) < 1e-9 and abs(c[-1]) < 1e-3 * np.max(np.abs(c))


def test_chirp_energy_stays_in_band():
    # Catches: missing taper / wrong band -> spectral splatter that would leave the channel band
    # after the SSB shift. Channel margin is >= 250 Hz each side (B >= 3.6 kHz vs 3.1 kHz speech).
    c = make_chirp(CFG)
    n = 1 << 16
    p = np.abs(np.fft.rfft(c, n)) ** 2
    f = np.fft.rfftfreq(n, 1 / FS)
    out = p[(f < 250) | (f > 3450)].sum() / p.sum()
    assert 10 * np.log10(out) < -40


def test_chirp_is_deterministic():
    assert np.array_equal(make_chirp(CFG), make_chirp(CFG))


# --- assemble_tx -------------------------------------------------------------

def test_assemble_tx_layout():
    clean = np.linspace(-0.1, 0.1, 16000)
    chirp = make_chirp(CFG)
    tx, speech_start = assemble_tx(clean, chirp, CFG)
    assert speech_start == 12000
    assert tx.shape == (8000 + 4000 + 16000,)
    assert np.array_equal(tx[:8000], chirp)
    assert np.all(tx[8000:12000] == 0)
    assert np.array_equal(tx[12000:], clean)


def test_assemble_tx_rejects_wrong_chirp_length():
    # Catches: passing a chirp generated with a different config (speech_start would be wrong).
    with pytest.raises(ValueError, match="chirp"):
        assemble_tx(np.ones(100), np.ones(7999), CFG)


# --- ensure_chirp_file -------------------------------------------------------

def test_ensure_chirp_file_writes_when_absent(tmp_path):
    p = tmp_path / "sub" / "chirp.npy"
    c = ensure_chirp_file(p, CFG)
    assert np.array_equal(np.load(p), c)
    assert np.array_equal(c, make_chirp(CFG))


def test_ensure_chirp_file_reuses_matching_file(tmp_path):
    p = tmp_path / "chirp.npy"
    ensure_chirp_file(p, CFG)
    mtime = p.stat().st_mtime_ns
    ensure_chirp_file(p, CFG)
    assert p.stat().st_mtime_ns == mtime  # not rewritten


def test_ensure_chirp_file_refuses_to_overwrite_different_chirp(tmp_path):
    # Catches: silently overwriting data/ (CLAUDE.md: ask before overwriting anything under data/).
    p = tmp_path / "chirp.npy"
    np.save(p, np.zeros(8000))
    with pytest.raises(ValueError, match="differs"):
        ensure_chirp_file(p, CFG)
    assert np.all(np.load(p) == 0)
