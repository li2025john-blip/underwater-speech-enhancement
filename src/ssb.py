"""SSB shift up (Step 5) / shift down (Step 7).

Upper-sideband SSB: real(hilbert(x) * exp(+2j*pi*f_shift*t)), t = n/fs from 0, carrier phase 0.
f_shift = fc - mean(speech band), so speech occupies f_shift + [300, 3400] Hz, centered on fc.
"""
from fractions import Fraction

import numpy as np
from scipy.signal import hilbert, resample_poly

_MAX_DENOMINATOR = 1000  # resampling ratios must be exact small rationals (e.g. 3/1)


def compute_f_shift(fc, band_hz):
    """f_shift = fc - (lo + hi)/2 (CLAUDE.md fixed definition)."""
    return float(fc) - (band_hz[0] + band_hz[1]) / 2


def resample_to(x, fs_in, fs_out, axis=-1):
    """Polyphase resampling fs_in -> fs_out along `axis`; the ratio must be an exact small rational."""
    ratio = fs_out / fs_in
    frac = Fraction(ratio).limit_denominator(_MAX_DENOMINATOR)
    if abs(float(frac) - ratio) > 1e-12 * ratio:
        raise ValueError(f"resampling ratio {fs_out}/{fs_in} is not an exact small rational")
    return resample_poly(x, frac.numerator, frac.denominator, axis=axis)


def ssb_up(x, fs, f_shift):
    """Upper-sideband shift of real x by f_shift Hz. Same length, same power."""
    t = np.arange(x.shape[-1]) / fs
    return np.real(hilbert(x, axis=-1) * np.exp(2j * np.pi * f_shift * t))


def out_of_band_db(x, fs, lo, hi):
    """Energy outside [lo, hi] Hz relative to total energy, in dB (-inf if none)."""
    p = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(x.shape[-1], 1 / fs)
    out = p[(f < lo) | (f > hi)].sum()
    with np.errstate(divide="ignore"):
        return 10 * np.log10(out / p.sum())


def shift_up_for_channel(tx, cfg, ch):
    """Step 5: 16 kHz baseband tx -> passband at ssb.fs_passband_hz, centered on ch['fc_hz'].

    Raises ValueError if the passband rate violates Nyquist for the shifted speech, or if
    more than ssb.max_out_of_band_db of the energy falls outside ch's valid band.
    Returns (x_passband, f_shift).
    """
    lo, hi = cfg["clean_target"]["band_hz"]
    fs_pb = cfg["ssb"]["fs_passband_hz"]
    f_shift = compute_f_shift(ch["fc_hz"], (lo, hi))
    if not fs_pb > 2 * (f_shift + hi):
        raise ValueError(f"fs_passband {fs_pb} Hz violates Nyquist: need > 2*(f_shift + {hi}) "
                         f"= {2 * (f_shift + hi):.1f} Hz")
    x = ssb_up(resample_to(tx, cfg["audio"]["fs"], fs_pb), fs_pb, f_shift)
    oob = out_of_band_db(x, fs_pb, ch["band_lo_hz"], ch["band_hi_hz"])
    if oob > cfg["ssb"]["max_out_of_band_db"]:
        raise ValueError(f"shifted signal leaves the channel band [{ch['band_lo_hz']:.0f}, "
                         f"{ch['band_hi_hz']:.0f}] Hz: {oob:.1f} dB of energy outside")
    return x, f_shift




def ssb_down(r, fs, f_shift, lowpass_hz, order):
    """Upper-sideband shift down of real passband r (time on axis 0; (N,) or (N, M)).

    r is first band-passed (zero-phase) to f_shift + [0, lowpass_hz]: this is the low-pass,
    applied one-sided *before* the shift. Low-passing after real() is not enough: content
    below f_shift (channel noise in the lower part of the valid band) lands at negative
    frequencies after the shift and real() mirrors it into the speech band.
    Same f_shift and carrier phase (t = n/fs from 0) as ssb_up, for every hydrophone.
    """
    from scipy.signal import butter, sosfiltfilt

    r = np.asarray(r, dtype=float)
    sos = butter(order, [f_shift, f_shift + lowpass_hz], btype="bandpass", fs=fs, output="sos")
    rb = sosfiltfilt(sos, r, axis=0)
    t = np.arange(r.shape[0]) / fs
    if r.ndim == 2:
        t = t[:, None]
    return np.real(hilbert(rb, axis=0) * np.exp(-2j * np.pi * f_shift * t))


def shift_down_to_audio(r, cfg, f_shift):
    """Step 7: received passband r (N, M) at ssb.fs_passband_hz -> (N', M) audio at audio.fs."""
    s = cfg["ssb"]
    fs_pb = s["fs_passband_hz"]
    z = ssb_down(r, fs_pb, f_shift, s["downconvert_lowpass_hz"], s["lowpass_order"])
    return resample_to(z, fs_pb, cfg["audio"]["fs"], axis=0)
