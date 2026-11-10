"""Memory-bounded replay(): uwa_channels.replay() v0.10.0, with the time-varying impulse
response evaluated in blocks of `block` output samples.

The library evaluates the cubic-spline-interpolated impulse response at every output sample
for all taps at once (three n_out x L arrays per hydrophone: ~5 GB peak for a 12 s utterance on
yellow_1, L = 564). Each output sample's convolution only needs its own row of that matrix, so
evaluating the splines block by block gives the same result with O(block x L) memory.

Every other line follows uwa_channels/replay.py v0.10.0 (Oct 27 2026 drift fix included);
tests/test_replay_chunked.py checks equality with the library on every run in use. The
version is pinned: a different install raises instead of being assumed equivalent.
"""
from fractions import Fraction

import numpy as np
import scipy.signal as sg
from scipy.interpolate import CubicSpline

MIRRORED_VERSION = "0.10.0"


def _installed_version():
    import importlib.metadata
    return importlib.metadata.version("uwa-channels")


def replay_chunked(input, fs, array_index, channel, start, block=4096):
    """Same inputs/outputs as uwa_channels.replay(input, fs, array_index, channel, start),
    except that `start` is required (no random start) and f_resamp is not supported."""
    if _installed_version() != MIRRORED_VERSION:
        raise RuntimeError(f"replay_chunked mirrors uwa-channels {MIRRORED_VERSION}, but "
                           f"{_installed_version()} is installed; re-verify against the new replay()")
    if start is None:
        raise ValueError("start must be given explicitly")
    if "f_resamp" in channel:
        raise NotImplementedError("f_resamp is not supported by replay_chunked")
    from uwa_channels.replay import validate_inputs

    array_index = np.atleast_1d(array_index)
    validate_inputs(input, fs, array_index, channel)

    h_hat_real = np.asarray(channel["h_hat"]["real"])
    h_hat_imag = np.asarray(channel["h_hat"]["imag"])
    fs_delay = channel["params"]["fs_delay"][0, 0]
    fs_time = channel["params"]["fs_time"][0, 0]
    fc = channel["params"]["fc"][0, 0]
    M = len(array_index)
    L = h_hat_real.shape[2]

    frac = Fraction(fs_delay / fs).limit_denominator()
    baseband = input * np.exp(-2j * np.pi * fc * np.arange(input.shape[0]) / fs)
    baseband = sg.resample_poly(baseband, frac.numerator, frac.denominator)
    T = baseband.shape[0]

    buffer = 0
    if "phi_hat" in channel:
        phi_all = np.asarray(channel["phi_hat"])[:, array_index]
        phi_window = phi_all[start: start + T + L] - phi_all[start]
        buffer = max(0, int(np.ceil(-phi_window.min() / (2 * np.pi * fc) * fs_delay)))
    n_out = T + L + buffer

    zero_pad = np.zeros((L - 1,))
    baseband = np.concatenate((zero_pad, baseband, zero_pad))
    output = np.zeros((n_out, M), dtype=complex)
    channel_time = np.arange(h_hat_real.shape[0]) / fs_time
    signal_time = np.arange(start, start + n_out) / fs_delay

    ntc = T + L - 1
    bw = np.lib.stride_tricks.sliding_window_view(baseband, L)[:ntc]

    for m in range(M):
        spl_r = CubicSpline(channel_time, np.squeeze(h_hat_real[:, array_index[m], ::-1]), extrapolate=False)
        spl_i = CubicSpline(channel_time, np.squeeze(h_hat_imag[:, array_index[m], ::-1]), extrapolate=False)
        conv = np.empty(ntc, dtype=complex)
        for b0 in range(0, ntc, block):
            b1 = min(b0 + block, ntc)
            ts = signal_time[b0:b1]
            ir = np.nan_to_num(spl_r(ts), nan=0.0) + 1j * np.nan_to_num(spl_i(ts), nan=0.0)
            conv[b0:b1] = np.einsum("tl,tl->t", ir, bw[b0:b1])

        if "phi_hat" in channel:
            phi_hat = phi_all[:, m] - phi_all[start, m]
            output[:ntc, m] = conv * np.exp(1j * phi_hat[start: start + ntc])
            idx = np.minimum(np.arange(start, start + n_out), phi_hat.shape[0] - 1)
            drift = phi_hat[idx] / (2 * np.pi * fc)
            interp = CubicSpline(signal_time, output[:, m], extrapolate=False)(signal_time + drift)
            output[:, m] = np.nan_to_num(interp, nan=0.0)
        elif "theta_hat" in channel:
            theta_hat = np.asarray(channel["theta_hat"])[:, array_index[m]]
            output[:ntc, m] = conv * np.exp(1j * theta_hat[start: start + ntc])
        else:
            output[:ntc, m] = conv

    output = sg.resample_poly(output, frac.denominator, frac.numerator)
    output = 2 * np.real(output * np.exp(2j * np.pi * fc * np.arange(len(output))[:, None] / fs))
    return output
