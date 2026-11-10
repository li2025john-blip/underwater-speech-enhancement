"""Classical single-channel enhancement for the Block 2 baselines."""
import numpy as np
from scipy.signal import istft, stft


def peak_guard(x, max_peak):
    """Scale x down only if it would clip in PCM_16 (all metrics are scale-invariant)."""
    peak = np.max(np.abs(x)) if len(x) else 0.0
    return x * (max_peak / peak) if peak > max_peak else x


def wiener_filter(x, noise, wc, fs=16000):
    """STFT Wiener filter with a decision-directed a-priori SNR (Ephraim & Malah 1984).

    The noise PSD is the mean periodogram of `noise` (the example's noise-only gap). Gain
    G = xi / (1 + xi), floored at wc["gain_floor"]; xi = a |S_prev|^2 / Pn + (1 - a) max(gamma - 1, 0).
    A zero noise estimate leaves x unchanged. Output has len(x) samples.
    """
    n_fft, hop = wc["n_fft"], wc["hop"]
    kw = dict(fs=fs, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    _, _, Y = stft(x, **kw)
    _, _, N = stft(noise, boundary=None, padded=False, **kw)    # interior frames only: unbiased PSD
    pn = np.mean(np.abs(N) ** 2, axis=1)
    valid = pn > 1e-20
    pn_safe = np.where(valid, pn, 1.0)
    a, floor = wc["dd_alpha"], wc["gain_floor"]
    S = np.empty_like(Y)
    prev = np.zeros(Y.shape[0])
    for k in range(Y.shape[1]):
        p = np.abs(Y[:, k]) ** 2
        gamma = p / pn_safe
        xi = a * prev / pn_safe + (1 - a) * np.maximum(gamma - 1, 0)
        g = np.where(valid, np.maximum(xi / (1 + xi), floor), 1.0)
        S[:, k] = g * Y[:, k]
        prev = np.abs(S[:, k]) ** 2
    _, y = istft(S, **kw)
    y = y[:len(x)]
    return np.pad(y, (0, len(x) - len(y))) if len(y) < len(x) else y
