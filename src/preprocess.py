"""Preprocessing: clean target (Step 3), chirp + gap (Step 4), alignment (Step 8).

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



def chirp_lag(rx, chirp, max_lag):
    """Lag in [0, max_lag] maximizing the normalized analytic correlation with the chirp.

    peak(k) = |sum_n a_rx[k+n] conj(a_c[n])| / (||a_c|| * ||a_rx[k : k+len(chirp)]||), a_* analytic
    signals. The magnitude makes it invariant to the carrier phase rotation the channel
    applies; the local normalization makes it invariant to gain. Returns (lag, peak in [0, 1]).
    """
    from scipy.signal import correlate, hilbert

    n_c = len(chirp)
    a = hilbert(np.asarray(rx, dtype=float))[: max_lag + n_c]
    if len(a) < n_c:
        raise ValueError("received signal shorter than the chirp")
    ac = hilbert(np.asarray(chirp, dtype=float))
    corr = np.abs(correlate(a, ac, mode="valid"))            # lags 0 .. len(a) - n_c
    e = np.concatenate([[0.0], np.cumsum(np.abs(a) ** 2)])
    win = np.sqrt(np.maximum(e[n_c:] - e[:-n_c], 0.0))[: len(corr)]
    norm = corr / (np.linalg.norm(ac) * np.maximum(win, np.finfo(float).tiny))
    lag = int(np.argmax(norm))
    return lag, float(norm[lag])


def align_and_crop(rx, chirp, n_clean, cfg):
    """Step 8: find the chirp on the reference hydrophone, crop all M channels identically.

    rx: (N, M) received audio at audio.fs. Speech starts at lag + chirp + gap. Returns
    {"rx": (n_clean, M), "gap": noise-only (n, M) segment between the chirp's multipath tail
    (alignment.gap_guard_s) and speech start, "chirp": received chirp plus its multipath tail
    (n_chirp + gap_guard samples from the detected lag, (n, M); ends where "gap" starts),
    "lag", "speech_start", "corr_peak",
    "fail" (peak < alignment.min_corr_peak), "truncated" (crop ran past the end; zero-padded)}.
    """
    fs, a, c = cfg["audio"]["fs"], cfg["alignment"], cfg["chirp"]
    rx = np.asarray(rx)
    n_chirp, n_gap = len(chirp), int(round(c["gap_s"] * fs))
    lag, peak = chirp_lag(rx[:, a["reference_hydrophone"]], chirp, int(round(a["max_lag_s"] * fs)))
    s0 = lag + n_chirp + n_gap
    seg = rx[s0: s0 + n_clean]
    truncated = len(seg) < n_clean
    if truncated:
        seg = np.concatenate([seg, np.zeros((n_clean - len(seg), rx.shape[1]), dtype=rx.dtype)])
    g0 = lag + n_chirp + int(round(a["gap_guard_s"] * fs))
    gap = rx[g0: s0]
    return {"rx": seg, "gap": gap, "chirp": rx[lag: g0], "lag": lag, "speech_start": s0, "corr_peak": peak,
            "fail": bool(peak < a["min_corr_peak"]), "truncated": bool(truncated)}


def noise_free_from_pair(rx_a, alpha_a, gain_a, rx_b, alpha_b, gain_b):
    """Noise-free received audio y from two saved test examples of one utterance.

    Test examples share the channel draw and the noise realization w, and every processing step
    after mixing is linear, so a saved example is rx_s = gain_s * (y + alpha_s * w) (same crop, i.e.
    same align_lag). Eliminating w: y = (alpha_b rx_a / g_a - alpha_a rx_b / g_b) / (alpha_b - alpha_a).
    """
    if np.isclose(alpha_a, alpha_b):
        raise ValueError("need two different noise gains")
    return (alpha_b * rx_a / gain_a - alpha_a * rx_b / gain_b) / (alpha_b - alpha_a)
