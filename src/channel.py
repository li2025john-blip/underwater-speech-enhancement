"""Channel / noise metadata, replay and noise helpers (uwa-channels wrappers).

Field conventions follow https://uwa-channels.github.io/docs/file_specifications/
and the uwa_channels source (v0.10.0):

* ``h_hat`` is reported by h5py as ``[time, receiver, delay]``.
* duration  = n_time / params.fs_time
* M_file    = n_receiver
* valid band ~= fc +/- R/2 with symbol rate R = params.fs_delay / meta.nsd
  (meta.nsd defaults to 2 when absent).
* noise: M = beta.shape[-1] (beta is (L+1, M, M) in h5py, (M, M, L+1) in v5).
"""

import numpy as np


def _scalar(x):
    return float(np.asarray(x).ravel()[0])


def _matlab_str(x):
    """Decode a MATLAB char array (uint16 codes) to str; None if not text."""
    a = np.asarray(x)
    if a.dtype.kind in "ui" and a.size > 0:
        try:
            return "".join(map(chr, a.ravel())).strip()
        except (ValueError, OverflowError):
            return None
    if a.dtype.kind in "US":
        return str(a.ravel()[0]).strip()
    return None


def _get(group, key):
    try:
        return group[key]
    except (KeyError, TypeError, ValueError):
        return None


def channel_info(ch, default_nsd=2):
    """Metadata of an opened channel (h5py.File or uwa_channels.load_channel dict).

    Reads only shapes and small fields; never loads h_hat.
    """
    params = ch["params"]
    fc = _scalar(params["fc"])
    fs_delay = _scalar(params["fs_delay"])
    fs_time = _scalar(params["fs_time"])
    # .shape only: indexing ["real"] on an h5py compound dataset reads all of it.
    n_time, n_rx, n_delay = ch["h_hat"].shape

    meta = _get(ch, "meta")
    nsd = _get(meta, "nsd") if meta is not None else None
    nsd_source = "meta.nsd" if nsd is not None else "default"
    nsd = _scalar(nsd) if nsd is not None else float(default_nsd)
    R = fs_delay / nsd

    description = codename = None
    if meta is not None:
        d, c = _get(meta, "description"), _get(meta, "codename")
        description = _matlab_str(d[()] if hasattr(d, "shape") else d) if d is not None else None
        codename = _matlab_str(c[()] if hasattr(c, "shape") else c) if c is not None else None

    if "phi_hat" in ch:
        tracking = "phi_hat (delay+phase)"
    elif "theta_hat" in ch:
        tracking = "theta_hat (phase)"
    else:
        tracking = "none (static)"

    return {
        "fc_hz": fc,
        "fs_delay_hz": fs_delay,
        "fs_time_hz": fs_time,
        "nsd": nsd,
        "nsd_source": nsd_source,
        "bandwidth_hz": R,
        "band_lo_hz": fc - R / 2,
        "band_hi_hz": fc + R / 2,
        "n_hydrophones": int(n_rx),
        "n_delay_taps": int(n_delay),
        "delay_spread_ms": 1e3 * n_delay / fs_delay,
        "duration_s": n_time / fs_time,
        "tracking": tracking,
        "has_f_resamp": "f_resamp" in ch,
        "version": _scalar(ch["version"]),
        "codename": codename,
        "description": description,
    }


def noise_info(noise):
    """Metadata of an opened noise model (h5py.File or load_noise dict)."""
    beta_shape = noise["beta"].shape
    # h5py: (L+1, M, M); scipy v5: (M, M, L+1) -- the two square axes are M.
    M = beta_shape[1] if beta_shape[1] == beta_shape[2] else beta_shape[0]
    return {
        "noise_fc_hz": _scalar(noise["fc"]),
        "noise_bandwidth_hz": _scalar(noise["R"]),
        "noise_fs_hz": _scalar(noise["Fs"]),
        "noise_alpha": _scalar(noise["alpha"]),
        "noise_M": int(M),
    }



_LIST_COLUMNS = ("noise_files", "noise_alpha")  # ';'-separated in results/channels.csv


def _parse_cell(v):
    if v in ("True", "False"):
        return v == "True"
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def load_channel_table(path):
    """Read results/channels.csv -> {channel: {column: value}} with numbers/bools parsed
    and ';'-separated list columns (noise_files, noise_alpha) split into lists."""
    import csv

    table = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rec = {}
            for k, v in row.items():
                if k in _LIST_COLUMNS:
                    rec[k] = [_parse_cell(s) for s in v.split(";")] if v else []
                else:
                    rec[k] = _parse_cell(v)
            table[row["channel"]] = rec
    return table
