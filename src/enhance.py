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


def _shift(v, lag):
    """out[m] = v[m - lag], zero-filled."""
    out = np.zeros_like(v)
    if lag >= 0:
        out[lag:] = v[:len(v) - lag]
    else:
        out[:lag] = v[-lag:]
    return out


def delay_and_sum(x, fs, dc):
    """(T, M) received audio -> (T,) phase-aligned delay-and-sum onto hydrophone 0.

    Each channel k is shifted by the integer lag (|lag| <= dc["max_lag_ms"]) maximizing the
    |cross-correlation| of the analytic signals with channel 0, then its carrier phase is aligned to
    channel 0 per dc["segment_s"] segment (angle of sum a0 * conj(ak), 50% periodic-Hann overlap-add),
    and the channels are averaged. The channels are SSB-downconverted audio whose carrier phase differs
    between hydrophones and drifts, so a plain delay sum would partly cancel."""
    from scipy.signal import correlate, correlation_lags, hilbert

    x = np.asarray(x, dtype=np.float64)
    t, m = x.shape
    a = hilbert(x, axis=0)
    ref = a[:, 0]
    max_lag = int(round(dc["max_lag_ms"] * fs / 1000))
    seg = int(round(dc["segment_s"] * fs))
    hop = seg // 2
    win = np.hanning(seg + 1)[:-1]                       # periodic: 50% overlaps sum to 1
    pad = seg
    refp = np.pad(ref, (pad, pad))
    out = x[:, 0].copy()
    for k in range(1, m):
        c = correlate(ref, a[:, k], mode="full", method="fft")
        lags = correlation_lags(t, t, mode="full")
        ok = np.abs(lags) <= max_lag
        lag = int(lags[ok][np.argmax(np.abs(c[ok]))])
        ak = np.pad(_shift(a[:, k], lag), (pad, pad))
        acc = np.zeros(len(ak), dtype=complex)
        for s in range(0, len(ak) - seg + 1, hop):
            phi = np.angle(np.sum(refp[s:s + seg] * np.conj(ak[s:s + seg])))
            acc[s:s + seg] += win * ak[s:s + seg] * np.exp(1j * phi)
        out += np.real(acc[pad:pad + t])
    return out / m


def align_channels(x, fs, ac):
    """(T, M) received audio -> (T, M) with each channel k aligned onto hydrophone 0: shifted by the
    integer lag and rotated by the single complex phase of the analytic cross-correlation peak
    (|lag| <= ac["max_lag_ms"], peak chosen by magnitude, so a polarity flip is a phase of pi).
    Channel 0 is returned unchanged. Per utterance; no learned or tuned parameters."""
    from scipy.signal import correlate, correlation_lags, hilbert

    x = np.asarray(x, dtype=np.float64)
    t, m = x.shape
    a = hilbert(x, axis=0)
    max_lag = int(round(ac["max_lag_ms"] * fs / 1000))
    lags = correlation_lags(t, t, mode="full")
    ok = np.abs(lags) <= max_lag
    out = x.copy()
    for k in range(1, m):
        c = correlate(a[:, 0], a[:, k], mode="full", method="fft")[ok]
        i = int(np.argmax(np.abs(c)))
        out[:, k] = np.real(_shift(a[:, k], int(lags[ok][i])) * np.exp(1j * np.angle(c[i])))
    return out
