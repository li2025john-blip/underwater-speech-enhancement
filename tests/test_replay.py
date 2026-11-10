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
    s = example_seed(230, "test_seen", "1272-128104-0000", 10)
    assert s == example_seed(230, "test_seen", "1272-128104-0000", 10)
    assert 0 <= s < 2 ** 32


@pytest.mark.parametrize("args", [
    (231, "test_seen", "1272-128104-0000", 10),
    (230, "test_unseen", "1272-128104-0000", 10),
    (230, "test_seen", "1272-128104-0003", 10),
    (230, "test_seen", "1272-128104-0000", 0),
    (230, "test_seen", "1272-128104-0000", None),
])
def test_seed_changes_with_every_field(args):
    assert example_seed(*args) != example_seed(230, "test_seen", "1272-128104-0000", 10)


def test_seed_stable_across_processes():
    # Catches: Python's hash(), which is salted per process (PYTHONHASHSEED).
    code = "from src.channel import example_seed; print(example_seed(230, 'val', 'x-1', None))"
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


@needs_data
@pytest.mark.parametrize("split, snr", [("test_unseen", -5), ("test_seen", 20)])
def test_simulate_example_end_to_end(cfg, tx, split, snr):
    from src.channel import simulate_example
    utt, x, s0, n_speech = tx
    a = simulate_example(x, s0, n_speech, cfg, split, utt, snr, ROOT)
    b = simulate_example(x, s0, n_speech, cfg, split, utt, snr, ROOT)
    m = a["meta"]
    np.testing.assert_array_equal(a["r"], b["r"])                 # reproducible
    assert m == b["meta"]
    assert a["r"].shape == a["y"].shape and a["r"].shape[1] == 4
    assert m["seed"] == example_seed(cfg["seed"], split, utt, snr)
    assert m["snr_requested_db"] == snr
    assert m["snr_measured_db"] == pytest.approx(snr, abs=0.05)
    assert m["hydrophones"] == "0;1;2;3"
    fams = cfg["channels"]["train_families"] if split == "test_seen" else cfg["channels"]["held_out_families"]
    assert m["family"] in fams and m["channel"] in cfg["channels"]["runs"][m["family"]]
    lo, hi = split_window(split, m["run_samples"], cfg["channels"]["time_split"]["train_val_fraction"])
    assert lo <= m["start"] and m["start"] + m["replay_samples"] <= hi


@needs_data
def test_simulate_example_random_snr_for_train(cfg, tx):
    from src.channel import simulate_example
    utt, x, s0, n_speech = tx
    m = simulate_example(x, s0, n_speech, cfg, "train", utt, None, ROOT)["meta"]
    lo, hi = cfg["snr"]["train_val_uniform_db"]
    assert lo <= m["snr_requested_db"] <= hi
    assert m["snr_measured_db"] == pytest.approx(m["snr_requested_db"], abs=0.05)
    assert m["seed"] == example_seed(cfg["seed"], "train", utt, None)
