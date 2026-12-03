"""Step 6 unit checks: seeding, channel/start choice, in-band SNR, noise scaling, replay.

Hand-derived expectations are literals. Integration tests on the real channel files are
skipped when data/channels/ is absent.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.channel import (
    choose_family_run,
    choose_start,
    example_seed,
    inband_power,
    noise_alpha,
    replay_samples_needed,
    speech_region,
    split_window,
)

ROOT = Path(__file__).resolve().parents[1]


# --- example_seed --------------------------------------------------------------

def test_seed_is_deterministic_and_32bit():
    s = example_seed(230, "test_seen", "1272-128104-0000")
    assert s == example_seed(230, "test_seen", "1272-128104-0000")
    assert 0 <= s < 2 ** 32


@pytest.mark.parametrize("args", [
    (231, "test_seen", "1272-128104-0000"),
    (230, "test_unseen", "1272-128104-0000"),
    (230, "test_seen", "1272-128104-0003"),
])
def test_seed_changes_with_every_field(args):
    assert example_seed(*args) != example_seed(230, "test_seen", "1272-128104-0000")


def test_seed_takes_no_snr():
    # User 2026-11-10: test channel choices must not depend on SNR.
    with pytest.raises(TypeError):
        example_seed(230, "test_seen", "u", 10)


def test_seed_stable_across_processes():
    # Catches: Python's hash(), which is salted per process (PYTHONHASHSEED).
    code = "from src.channel import example_seed; print(example_seed(230, 'val', 'x-1'))"
    outs = set()
    for hs in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": hs}
        outs.add(subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                                capture_output=True, text=True, check=True).stdout.strip())
    assert len(outs) == 1


# --- choose_family_run ---------------------------------------------------------

def test_family_sampled_uniformly_not_by_run_count():
    # Catches: uniform over the flattened run list (family a would get 10%, not 50%).
    runs = {"a": ["a1"], "b": [f"b{i}" for i in range(9)]}
    rng = np.random.default_rng(0)
    draws = [choose_family_run(rng, ["a", "b"], runs) for _ in range(20000)]
    frac_a = np.mean([f == "a" for f, _ in draws])
    assert frac_a == pytest.approx(0.5, abs=0.02)
    b_runs = [r for f, r in draws if f == "b"]
    counts = np.array([b_runs.count(f"b{i}") for i in range(9)]) / len(b_runs)
    assert np.allclose(counts, 1 / 9, atol=0.015)


def test_family_with_no_runs_is_skipped():
    rng = np.random.default_rng(0)
    draws = {choose_family_run(rng, ["black", "pink"], {"black": ["black"], "pink": []})
             for _ in range(200)}
    assert draws == {("black", "black")}


def test_no_runs_at_all_raises():
    with pytest.raises(ValueError):
        choose_family_run(np.random.default_rng(0), ["pink"], {"pink": []})


# --- split_window / choose_start / replay_samples_needed -------------------------

@pytest.mark.parametrize("split, expected", [
    ("train", (0, 700)), ("val", (0, 700)), ("test_seen", (700, 1000)), ("test_unseen", (0, 1000)),
])
def test_split_window(split, expected):
    assert split_window(split, 1000, 0.7) == expected


def test_split_window_rejects_unknown_split():
    with pytest.raises(ValueError):
        split_window("test", 1000, 0.7)


def test_start_keeps_entire_replay_inside_window():
    rng = np.random.default_rng(1)
    for _ in range(2000):
        s = choose_start(rng, (700, 1000), 250)
        assert 700 <= s and s + 250 <= 1000


def test_start_exact_fit_and_overflow():
    assert choose_start(np.random.default_rng(0), (700, 1000), 300) == 700
    with pytest.raises(ValueError):
        choose_start(np.random.default_rng(0), (700, 1000), 301)


def test_replay_samples_needed():
    # 1 s at 48 kHz -> 25000 samples at fs_delay 25 kHz, + 176 taps + 50 drift margin.
    assert replay_samples_needed(48000, 48000, 25000.0, 176, 50) == 25226


# --- speech_region / inband_power / noise_alpha --------------------------------

def test_speech_region_maps_16k_indices_to_passband():
    # speech at 16 kHz samples [12000, 28000) -> 48 kHz [36000, 84000), + 100 delay-spread samples.
    assert speech_region(12000, 16000, 16000, 48000, 100) == slice(36000, 84100)


def test_inband_power_band_region_and_hydrophone_average():
    # Catches: full-band power (5 kHz tone leaks in), whole-signal power (burst leaks in),
    # or sum instead of mean over hydrophones.
    fs, n = 48000, 96000
    t = np.arange(n) / fs
    region = slice(24000, 72000)
    x = np.zeros((n, 2))
    x[:, 0] = np.sin(2 * np.pi * 13000 * t) + np.sin(2 * np.pi * 5000 * t)   # in-band power 0.5
    x[:, 1] = np.sqrt(3) * np.sin(2 * np.pi * 12000 * t)                     # in-band power 1.5
    x[:12000, :] += 50 * np.sin(2 * np.pi * 13000 * t[:12000, None])         # outside region
    p = inband_power(x, fs, (11450, 14550), 8, region)
    assert p == pytest.approx(1.0, rel=0.01)


def test_noise_alpha():
    # sqrt(2 / (0.5 * 10)) = sqrt(0.4)
    assert noise_alpha(2.0, 0.5, 10.0) == pytest.approx(0.6324555320, rel=1e-9)


# --- integration with real channel files ---------------------------------------

DATA = ROOT / "data" / "channels" / "black.mat"
needs_data = pytest.mark.skipif(not DATA.exists(), reason="channel files not downloaded")


@pytest.fixture(scope="module")
def cfg():
    import yaml
    return yaml.safe_load(open(ROOT / "configs" / "data.yaml"))


@pytest.fixture(scope="module")
def tx(cfg):
    import csv
    from src.preprocess import assemble_tx, clean_target, make_chirp
    r = next(csv.DictReader(open(ROOT / "manifests" / "test.csv")))
    clean = clean_target(ROOT / r["path"], cfg)
    tx, s0 = assemble_tx(clean, make_chirp(cfg), cfg)
    return r["id"], tx, s0, len(clean)


@needs_data
def test_subset_channel_replay_matches_h5py_replay(cfg):
    # Our in-memory hydrophone subset must give exactly what replay() gives on the raw file.
    import h5py
    from uwa_channels import replay
    from src.channel import load_channel_subset
    from src.preprocess import make_chirp
    from src.ssb import shift_up_for_channel
    from src.channel import load_channel_table
    ch = load_channel_table(ROOT / cfg["channels"]["noise_table"])["black"]
    x, _ = shift_up_for_channel(make_chirp(cfg), cfg, ch)
    fs = cfg["ssb"]["fs_passband_hz"]
    hyd = cfg["channels"]["hydrophones"]
    with h5py.File(DATA) as f:
        y_ref = replay(x, fs, hyd, f, start=5000)
    sub = load_channel_subset(DATA, hyd)
    y = replay(x, fs, list(range(len(hyd))), sub, start=5000)
    np.testing.assert_array_equal(y, y_ref)


@pytest.fixture(scope="module")
def sim_seen(cfg, tx):
    from src.channel import simulate_channel
    utt, x, s0, n_speech = tx
    return simulate_channel(x, s0, n_speech, cfg, "test_seen", utt, ROOT)


@needs_data
def test_simulate_channel_reproducible_and_in_window(cfg, tx, sim_seen):
    from src.channel import simulate_channel
    utt, x, s0, n_speech = tx
    again = simulate_channel(x, s0, n_speech, cfg, "test_seen", utt, ROOT)
    np.testing.assert_array_equal(again["y"], sim_seen["y"])
    np.testing.assert_array_equal(again["w_unit"], sim_seen["w_unit"])
    m = sim_seen["meta"]
    assert m == again["meta"]
    assert m["seed"] == example_seed(cfg["seed"], "test_seen", utt)
    assert m["snr_random_db"] is None
    assert m["hydrophones"] == "0;1;2;3"
    assert m["family"] in cfg["channels"]["train_families"]
    lo, hi = split_window("test_seen", m["run_samples"], cfg["channels"]["time_split"]["train_val_fraction"])
    assert lo <= m["start"] and m["start"] + m["replay_samples"] <= hi


@needs_data
def test_test_split_same_channel_and_noise_across_snrs(cfg, sim_seen):
    # Only alpha may differ between grid SNRs: r - y is the same noise realization, rescaled.
    from src.channel import mix_at_snr
    lo, hi = mix_at_snr(sim_seen, -5, cfg), mix_at_snr(sim_seen, 20, cfg)
    ratio = lo["meta"]["noise_alpha"] / hi["meta"]["noise_alpha"]
    assert ratio == pytest.approx(10 ** (25 / 20), rel=1e-9)
    np.testing.assert_allclose(lo["r"] - sim_seen["y"], ratio * (hi["r"] - sim_seen["y"]),
                               rtol=0, atol=1e-12 * np.abs(lo["r"]).max())
    drop = {"snr_requested_db", "snr_measured_db", "noise_alpha", "snr_audio_db"}
    assert {k: v for k, v in lo["meta"].items() if k not in drop} == \
           {k: v for k, v in hi["meta"].items() if k not in drop}


@needs_data
@pytest.mark.parametrize("snr", [-5, 0, 10, 20])
def test_mix_at_snr_measured_and_audio_band(cfg, sim_seen, snr):
    from src.channel import mix_at_snr
    m = mix_at_snr(sim_seen, snr, cfg)["meta"]
    assert m["snr_requested_db"] == snr
    assert m["snr_measured_db"] == pytest.approx(snr, abs=0.05)
    # Step 7 measurement: audio-band SNR after shift-down lands +0.3..+1.2 dB above requested.
    assert 0.0 <= m["snr_audio_db"] - snr <= 1.5


@needs_data
def test_mix_r16_equals_shift_down_of_r(cfg, sim_seen):
    # mix_at_snr builds r16 = y16 + alpha*w16 (shift-down is linear); must equal shifting r.
    from src.channel import mix_at_snr
    from src.ssb import shift_down_to_audio
    out = mix_at_snr(sim_seen, 0, cfg)
    ref = shift_down_to_audio(out["r"], cfg, sim_seen["meta"]["f_shift_hz"])
    np.testing.assert_allclose(out["r16"], ref, rtol=0, atol=1e-10 * np.abs(ref).max())


@needs_data
def test_train_snr_drawn_in_range(cfg, tx):
    from src.channel import mix_at_snr, simulate_channel
    utt, x, s0, n_speech = tx
    sim = simulate_channel(x, s0, n_speech, cfg, "train", utt, ROOT)
    lo, hi = cfg["snr"]["train_val_uniform_db"]
    snr = sim["meta"]["snr_random_db"]
    assert lo <= snr <= hi
    assert mix_at_snr(sim, snr, cfg)["meta"]["snr_measured_db"] == pytest.approx(snr, abs=0.05)
    assert sim["meta"]["seed"] == example_seed(cfg["seed"], "train", utt)


@needs_data
def test_probe_residual_black_small(cfg):
    # black at start 575000: probe chirp in the speech slot lands within ~1 ms of crop index 0
    # (Step 8 probe measurement: black offsets -11..+3 samples).
    from src.channel import load_channel_subset, load_channel_table, probe_residual
    ch = load_channel_table(ROOT / cfg["channels"]["noise_table"])["black"]
    sub = load_channel_subset(DATA, cfg["channels"]["hydrophones"])
    off = probe_residual(cfg, sub, ch, 575000)
    assert isinstance(off, int) and abs(off) <= 16


def _synthetic_channel(tap_before, tap_after, switch_s, n_time=400, fs_time=100.0, L=200):
    """Static-gain channel (no phase/delay tracking) whose single tap index jumps at switch_s."""
    h = np.zeros((n_time, 4, L))
    t = np.arange(n_time) / fs_time
    h[t < switch_s, :, tap_before] = 1.0
    h[t >= switch_s, :, tap_after] = 1.0
    return {"h_hat": {"real": h, "imag": np.zeros_like(h)},
            "params": {"fc": np.array([[18000.0]]), "fs_delay": np.array([[25000.0]]),
                       "fs_time": np.array([[fs_time]])},
            "version": np.array([[1.0]])}


BLACK_ROW = {"fc_hz": 18000.0, "band_lo_hz": 11750.0, "band_hi_hz": 24250.0}


def test_probe_residual_zero_for_static_channel(cfg):
    from src.channel import probe_residual
    sub = _synthetic_channel(40, 40, 99.0)
    assert abs(probe_residual(cfg, sub, BLACK_ROW, 0)) <= 1


def test_probe_residual_measures_arrival_switch(cfg):
    # Tap moves 80 samples at fs_delay 25 kHz (3.2 ms = 51.2 samples at 16 kHz) between the
    # first chirp (0-0.5 s) and the speech slot (0.75 s): residual must be ~ +51.
    from src.channel import probe_residual
    sub = _synthetic_channel(40, 120, 0.62)
    assert probe_residual(cfg, sub, BLACK_ROW, 0) == pytest.approx(51, abs=2)


@needs_data
def test_recorded_residual_is_probe_at_the_example_start(cfg):
    # 1089-134686-0024 (test_seen) draws purple_3 with residual 26 samples at its own start but
    # 2 at start + 20000 (measured), so a probe replayed at the wrong start is caught.
    import csv
    from src.channel import load_channel_subset, load_channel_table, probe_residual, simulate_channel
    from src.preprocess import assemble_tx, clean_target, make_chirp
    row = next(r for r in csv.DictReader(open(ROOT / "manifests" / "test.csv")) if r["id"] == "1089-134686-0024")
    clean = clean_target(ROOT / row["path"], cfg)
    tx, s0 = assemble_tx(clean, make_chirp(cfg), cfg)
    m = simulate_channel(tx, s0, len(clean), cfg, "test_seen", row["id"], ROOT)["meta"]
    assert m["channel"] == "purple_3"
    ch = load_channel_table(ROOT / cfg["channels"]["noise_table"])[m["channel"]]
    sub = load_channel_subset(ROOT / "data" / "channels" / f"{m['channel']}.mat", cfg["channels"]["hydrophones"])
    assert m["align_residual_samples"] == probe_residual(cfg, sub, ch, m["start"]) == 26


# --- P0+ extended run pool (training only) ------------------------------------------

def test_train_run_pool_only_for_listed_train_utterances():
    import yaml
    from src.channel import train_run_pool
    cfg = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "configs" / "data.yaml"))
    base = cfg["channels"]["runs"]
    for split in ("val", "test_seen", "test_unseen"):          # never extended, even if listed
        assert train_run_pool(cfg, split, "u", {"u"}) == (base, "base")
    assert train_run_pool(cfg, "train", "u", set()) == (base, "base")   # original 2000
    runs, pool = train_run_pool(cfg, "train", "u", {"u"})
    assert pool == "extended"
    for fam in cfg["channels"]["train_families"]:
        assert runs[fam][: len(base[fam])] == base[fam]               # base runs first, unchanged
        assert set(runs[fam]) == set(base[fam]) | set(cfg["channels"]["extra_train_runs"].get(fam, []))
    for fam in cfg["channels"]["held_out_families"]:
        assert runs.get(fam, []) == base.get(fam, [])                 # held-out families untouched


def test_train_run_pool_rejects_held_out_family():
    import copy
    import pytest
    import yaml
    from src.channel import train_run_pool
    cfg = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "configs" / "data.yaml"))
    bad = copy.deepcopy(cfg)
    bad["channels"]["extra_train_runs"] = {"black": ["black_2"]}
    with pytest.raises(ValueError):
        train_run_pool(bad, "train", "u", {"u"})
