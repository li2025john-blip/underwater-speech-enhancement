"""Preprocessing: clean target (Step 3). Chirp and alignment (Steps 4, 8) to follow.

All parameters come from configs/data.yaml (passed in as `cfg`).
"""
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt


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
