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



# --- Step 6: replay and noise ---------------------------------------------------

def example_seed(base_seed, split, utt_id):
    """Per-example seed: SHA-256 of (base_seed, split, utt_id) -> uint32.

    No SNR in the key (user, 2026-11-10): on test splits the channel, start, noise file and
    noise realization are shared by every grid SNR, so only the noise gain differs. Independent
    of list position and of Python's per-process hash salt.
    """
    import hashlib

    key = f"{int(base_seed)}|{split}|{utt_id}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big")


def choose_family_run(rng, families, runs):
    """Family uniformly among those with runs, then a run uniformly within it."""
    available = [f for f in families if runs.get(f)]
    if not available:
        raise ValueError(f"no runs available for families {families}")
    fam = available[int(rng.integers(len(available)))]
    return fam, runs[fam][int(rng.integers(len(runs[fam])))]


def train_run_pool(cfg, split, utt_id, extra_ids):
    """(runs, pool name) for one example. P0+ (final report): train utterances in extra_ids (the
    manifests/train_extra.csv rows of batch >= channels.extra_train_runs_from_batch) sample from
    channels.runs + channels.extra_train_runs (training families only); every other example uses
    channels.runs unchanged, so its draws are exactly as before."""
    c = cfg["channels"]
    extra = c.get("extra_train_runs") or {}
    if split != "train" or utt_id not in extra_ids or not extra:
        return c["runs"], "base"
    bad = set(extra) - set(c["train_families"])
    if bad:
        raise ValueError(f"extra_train_runs for non-training families {sorted(bad)}")
    runs = {f: list(c["runs"].get(f, [])) + [r for r in extra.get(f, []) if r not in c["runs"].get(f, [])]
            for f in set(c["runs"]) | set(extra)}
    return runs, "extended"


def split_window(split, n_total, train_val_fraction):
    """[lo, hi) in fs_delay samples of the run that a split's replays must lie in."""
    cut = int(np.floor(train_val_fraction * n_total))
    windows = {"train": (0, cut), "val": (0, cut), "test_seen": (cut, n_total),
               "test_unseen": (0, n_total),
               "test_unseen_pink": (0, n_total)}     # post-freeze: held-out pink_1, whole run
    if split not in windows:
        raise ValueError(f"unknown split {split!r}; expected one of {sorted(windows)}")
    return windows[split]


def split_families_runs(cfg, split, runs):
    """(families, runs) a split samples from. channels.extra_test_splits (post-freeze, e.g.
    test_unseen_pink) name their own runs; other splits use the held-out / training families."""
    c = cfg["channels"]
    extra = (c.get("extra_test_splits") or {}).get(split)
    if extra:
        return list(extra["runs"]), {f: list(r) for f, r in extra["runs"].items()}
    families = c["held_out_families"] if split == "test_unseen" else c["train_families"]
    return families, (c["runs"] if runs is None else runs)


def choose_start(rng, window, n_needed):
    """Uniform start such that [start, start + n_needed) lies inside window."""
    lo, hi = window
    last = hi - n_needed
    if last < lo:
        raise ValueError(f"replay needs {n_needed} samples but window {window} holds {hi - lo}")
    return int(rng.integers(lo, last + 1))


def replay_samples_needed(n_passband, fs_passband, fs_delay, n_taps, drift_margin):
    """Channel samples (at fs_delay) a replay occupies: signal + delay spread + drift margin."""
    return int(np.ceil(n_passband * fs_delay / fs_passband)) + int(n_taps) + int(drift_margin)


def speech_region(speech_start, n_speech, fs_in, fs_passband, extra):
    """Slice of the received passband signal holding the speech (+ `extra` delay-spread samples)."""
    r = fs_passband / fs_in
    return slice(int(round(speech_start * r)), int(round((speech_start + n_speech) * r)) + int(extra))


def inband_power(x, fs, band, order, region):
    """Mean power of x band-passed to `band` (zero-phase), over `region`, averaged over hydrophones."""
    from scipy.signal import butter, sosfiltfilt

    sos = butter(order, band, btype="bandpass", fs=fs, output="sos")
    xf = sosfiltfilt(sos, np.asarray(x, dtype=float), axis=0)[region]
    return float(np.mean(np.mean(xf ** 2, axis=0)))


def noise_alpha(ps, pn, snr_db):
    """Noise gain so that ps / (alpha^2 pn) = 10^(snr_db/10)."""
    return float(np.sqrt(ps / (pn * 10 ** (snr_db / 10))))


_CHANNEL_CACHE = {}


def load_channel_subset(path, hydrophones):
    """Load a channel file into memory keeping only `hydrophones`, as a dict replay() accepts.

    Pass array_index = range(len(hydrophones)) to replay(). replay() on an h5py.File
    re-reads the whole h_hat on every call; this reads it once (cached per process).
    """
    import h5py

    key = (str(path), tuple(hydrophones))
    if key in _CHANNEL_CACHE:
        return _CHANNEL_CACHE[key]
    hyd = list(hydrophones)
    with h5py.File(path, "r") as f:
        if "f_resamp" in f:
            raise NotImplementedError(f"{path}: f_resamp subsetting not implemented")
        hh = f["h_hat"][:, hyd, :]
        ch = {
            "h_hat": {"real": np.ascontiguousarray(hh["real"]), "imag": np.ascontiguousarray(hh["imag"])},
            "params": {k: np.array(f["params"][k]) for k in ("fc", "fs_delay", "fs_time")},
            "version": np.array(f["version"]),
        }
        for k in ("phi_hat", "theta_hat"):
            if k in f:
                ch[k] = np.array(f[k][:, hyd])
    _CHANNEL_CACHE[key] = ch
    return ch


def probe_residual(cfg, sub, ch, start):
    """Residual alignment offset (16 kHz samples, signed) of this channel realization.

    Replays [chirp | gap | chirp | tail] at the same start through the same hydrophone subset,
    aligns it exactly as Step 8 does, and returns where the second chirp (sitting in the speech
    slot) lands relative to crop index 0, searched over +-alignment.probe_search_s. Nonzero when
    the strongest arrival changes between the chirp and the speech (time-varying multipath).
    """
    from src.preprocess import align_and_crop, chirp_lag, make_chirp
    from src.replay_chunked import replay_chunked
    from src.ssb import shift_down_to_audio, shift_up_for_channel

    a, fs = cfg["alignment"], cfg["audio"]["fs"]
    chirp = make_chirp(cfg)
    win = int(round(a["probe_search_s"] * fs))
    tail = int(round(a["max_lag_s"] * fs)) + win
    probe = np.concatenate([chirp, np.zeros(int(round(cfg["chirp"]["gap_s"] * fs))), chirp, np.zeros(tail)])
    x, f_shift = shift_up_for_channel(probe, cfg, ch)
    n_rx = np.asarray(sub["h_hat"]["real"]).shape[1]
    y = replay_chunked(x, cfg["ssb"]["fs_passband_hz"], list(range(n_rx)), sub, start=start,
                       block=cfg["channels"]["replay_block"])
    r16 = shift_down_to_audio(y, cfg, f_shift)
    s0 = align_and_crop(r16, chirp, len(chirp), cfg)["speech_start"]
    lag, _ = chirp_lag(r16[s0 - win:, a["reference_hydrophone"]], chirp, 2 * win)
    return int(lag - win)


def simulate_channel(tx, speech_start, n_speech, cfg, split, utt_id, root, runs=None):
    """Step 6, SNR-independent part: shift up, replay through a sampled channel, draw noise.

    tx: 16 kHz [chirp | gap | clean]; speech occupies tx[speech_start : speech_start + n_speech].
    Draw order from default_rng(seed): family, run, start, noise file, then (train/val only) SNR.
    runs: {family: [run, ...]} to sample from (default channels.runs); P0+ batches pass
    channels.runs extended by channels.extra_train_runs (see train_run_pool).
    Returns {"y", "w_unit" (passband, unscaled noise), "y16", "w16_unit" (shifted down),
    "ps", "pn_unit", "ps16", "pn16_unit", "region", "band", "meta"}; mix with mix_at_snr().
    """
    import h5py
    from pathlib import Path

    from uwa_channels import noisegen

    from src.replay_chunked import replay_chunked
    from src.ssb import shift_down_to_audio, shift_up_for_channel

    root = Path(root)
    c = cfg["channels"]
    seed = example_seed(cfg["seed"], split, utt_id)
    rng = np.random.default_rng(seed)

    families, pool = split_families_runs(cfg, split, runs)
    family, run = choose_family_run(rng, families, pool)
    ch = load_channel_table(root / c["noise_table"])[run]
    x_pb, f_shift = shift_up_for_channel(tx, cfg, ch)
    fs_pb = cfg["ssb"]["fs_passband_hz"]

    sub = load_channel_subset(root / cfg["paths"]["channels"] / f"{run}.mat", c["hydrophones"])
    fs_delay = float(sub["params"]["fs_delay"][0, 0])
    fs_time = float(sub["params"]["fs_time"][0, 0])
    n_time, _, n_taps = sub["h_hat"]["real"].shape
    run_samples = int(round(n_time / fs_time * fs_delay))
    window = split_window(split, run_samples, c["time_split"]["train_val_fraction"])
    margin = int(np.ceil(c["drift_margin_s"] * fs_delay))
    start = choose_start(rng, window, replay_samples_needed(len(x_pb), fs_pb, fs_delay, n_taps, margin))
    noise_file = str(ch["noise_files"][int(rng.integers(len(ch["noise_files"])))])
    snr_random = None if split.startswith("test") else float(rng.uniform(*cfg["snr"]["train_val_uniform_db"]))

    np.random.seed(seed)
    y = replay_chunked(x_pb, fs_pb, list(range(len(c["hydrophones"]))), sub, start=start,
                       block=c["replay_block"])
    replay_samples = int(np.ceil(y.shape[0] * fs_delay / fs_pb))
    if start + replay_samples > window[1]:
        raise RuntimeError(f"replay overran its window: start {start} + {replay_samples} > {window[1]}; "
                           "increase channels.drift_margin_s")
    np.random.seed(seed)
    with h5py.File(root / cfg["paths"]["channels"] / f"{noise_file}.mat", "r") as nf:
        w_unit = noisegen(y.shape, fs_pb, c["hydrophones"], nf)

    lo, hi = cfg["clean_target"]["band_hz"]
    band = (f_shift + lo, f_shift + hi)
    order = cfg["snr"]["bandpass_order"]
    fs = cfg["audio"]["fs"]
    region = speech_region(speech_start, n_speech, fs, fs_pb, int(np.ceil(n_taps * fs_pb / fs_delay)))
    region16 = speech_region(speech_start, n_speech, fs, fs, int(np.ceil(n_taps * fs / fs_delay)))
    y16, w16 = shift_down_to_audio(y, cfg, f_shift), shift_down_to_audio(w_unit, cfg, f_shift)

    meta = {
        "seed": seed, "family": family, "channel": run, "noise_file": noise_file,
        "hydrophones": ";".join(map(str, c["hydrophones"])), "start": start, "start_s": start / fs_delay,
        "run_samples": run_samples, "replay_samples": replay_samples, "fs_passband_hz": fs_pb,
        "f_shift_hz": f_shift, "snr_random_db": snr_random,
        "align_residual_samples": probe_residual(cfg, sub, ch, start),
    }
    return {"y": y, "w_unit": w_unit, "y16": y16, "w16_unit": w16, "region": region, "band": band,
            "ps": inband_power(y, fs_pb, band, order, region),
            "pn_unit": inband_power(w_unit, fs_pb, band, order, region),
            "ps16": inband_power(y16, fs, (lo, hi), order, region16),
            "pn16_unit": inband_power(w16, fs, (lo, hi), order, region16), "meta": meta}


def mix_at_snr(sim, snr_db, cfg):
    """Scale the simulated noise to the in-band SNR snr_db: r = y + alpha * w_unit.

    Returns {"r" (passband), "r16" (= y16 + alpha*w16_unit; shift-down is linear), "w", "meta"}
    with meta = sim meta + snr_requested_db, snr_measured_db (re-measured on alpha*w),
    speech_power, noise_power, noise_alpha, snr_audio_db (300-3400 Hz after shift-down).
    """
    fs_pb = cfg["ssb"]["fs_passband_hz"]
    order = cfg["snr"]["bandpass_order"]
    alpha = noise_alpha(sim["ps"], sim["pn_unit"], snr_db)
    w = alpha * sim["w_unit"]
    measured = 10 * np.log10(sim["ps"] / inband_power(w, fs_pb, sim["band"], order, sim["region"]))
    meta = {**sim["meta"], "snr_requested_db": float(snr_db), "snr_measured_db": float(measured),
            "speech_power": sim["ps"], "noise_power": sim["pn_unit"], "noise_alpha": alpha,
            "snr_audio_db": float(10 * np.log10(sim["ps16"] / (alpha ** 2 * sim["pn16_unit"])))}
    return {"r": sim["y"] + w, "r16": sim["y16"] + alpha * sim["w16_unit"], "w": w, "meta": meta}
