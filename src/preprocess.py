"""Preprocessing: clean target (Step 3), chirp + gap (Step 4). Alignment (Step 8) to follow.

All parameters come from configs/data.yaml (passed in as `cfg`).
"""
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, chirp as _sweep, sosfiltfilt
from scipy.signal.windows import tukey


def band_limit(x, fs, band_hz, order):
    """Zero-phase Butterworth band-pass (butter + sosfiltfilt) along the last axis."""
    sos = butter(order, band_hz, btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def rms_normalize(x, target_dbfs):
    """Scale x so its RMS equals target_dbfs (dB re full scale 1.0, amplitude)."""
    r = np.sqrt(np.mean(np.square(x)))
    if not np.isfinite(r) or r == 0:
        raise ValueError("cannot RMS-normalize a silent or non-finite signal")
    return x * (10 ** (target_dbfs / 20) / r)


def clean_target(path, cfg):
    """Step 3: load 16 kHz mono audio -> band-limit -> RMS-normalize.

    Raises ValueError on wrong sample rate, non-mono audio, or if the normalized
    signal would clip in a PCM_16 file (|x| >= 1).
    """
    x, fs = sf.read(Path(path), dtype="float64")
    if fs != cfg["audio"]["fs"]:
        raise ValueError(f"{path}: sample rate {fs} != expected {cfg['audio']['fs']}")
    if x.ndim != 1:
        raise ValueError(f"{path}: expected mono audio, got shape {x.shape}")
    ct = cfg["clean_target"]
    y = band_limit(x, fs, ct["band_hz"], ct["filter_order"])
    y = rms_normalize(y, ct["target_rms_dbfs"])
    peak = np.max(np.abs(y))
    if peak >= 1.0:
        raise ValueError(f"{path}: clean target would clip (peak {peak:.3f} >= 1.0)")
    return y



def make_chirp(cfg):
    """Step 4: fixed linear chirp f0->f1 at the speech rate, Tukey-tapered, RMS = clean target RMS.

    Deterministic (no randomness): the same config always gives the same chirp.
    """
    c, fs = cfg["chirp"], cfg["audio"]["fs"]
    n = int(round(c["duration_s"] * fs))
    t = np.arange(n) / fs
    x = _sweep(t, f0=c["f0_hz"], t1=c["duration_s"], f1=c["f1_hz"], method="linear", phi=-90)
    x = x * tukey(n, c["taper_fraction"])
    return rms_normalize(x, cfg["clean_target"]["target_rms_dbfs"])


def assemble_tx(clean, chirp, cfg):
    """Step 4: [chirp | gap of zeros | clean speech]. Returns (tx, speech_start_sample).

    The gap doubles as a noise-only segment for the Wiener baseline.
    """
    c, fs = cfg["chirp"], cfg["audio"]["fs"]
    n_chirp = int(round(c["duration_s"] * fs))
    if len(chirp) != n_chirp:
        raise ValueError(f"chirp has {len(chirp)} samples, config expects {n_chirp}")
    gap = np.zeros(int(round(c["gap_s"] * fs)), dtype=np.result_type(clean, chirp))
    tx = np.concatenate([chirp, gap, clean])
    return tx, n_chirp + len(gap)


def ensure_chirp_file(path, cfg):
    """Write the chirp to `path` if absent; if present, verify it matches and reuse it.

    Never overwrites a differing file (CLAUDE.md: ask before overwriting under data/).
    """
    path = Path(path)
    chirp = make_chirp(cfg)
    if path.exists():
        saved = np.load(path)
        if saved.shape != chirp.shape or not np.allclose(saved, chirp, rtol=0, atol=1e-12):
            raise ValueError(f"{path} differs from the chirp the current config produces; "
                             "remove it deliberately if the chirp config changed")
        return saved
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, chirp)
    return chirp
