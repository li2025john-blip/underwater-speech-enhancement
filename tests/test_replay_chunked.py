"""Chunked replay must reproduce uwa_channels.replay() (v0.10.0) on every run in use.

The wrapper only changes *how much* of the time-varying impulse response is held in memory at
once (time blocks); the math, and therefore the output, must be the same.
"""
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "configs" / "data.yaml"))
RUNS = [r for fam in CFG["channels"]["runs"].values() for r in fam]
needs_data = pytest.mark.skipif(not (ROOT / "data" / "channels" / "black.mat").exists(),
                                reason="channel files not downloaded")


@pytest.fixture(scope="module")
def tx_short():
    from src.preprocess import make_chirp
    rng = np.random.default_rng(0)
    speech_like = 0.03 * rng.standard_normal(8000)
    from src.preprocess import band_limit
    return np.concatenate([make_chirp(CFG), np.zeros(4000), band_limit(speech_like, 16000, [300, 3400], 8)])


@needs_data
@pytest.mark.parametrize("run", RUNS)
def test_chunked_matches_library_replay(run, tx_short):
    from uwa_channels import replay
    from src.channel import load_channel_subset, load_channel_table
    from src.replay_chunked import replay_chunked
    from src.ssb import shift_up_for_channel

    ch = load_channel_table(ROOT / CFG["channels"]["noise_table"])[run]
    x, _ = shift_up_for_channel(tx_short, CFG, ch)
    sub = load_channel_subset(ROOT / "data" / "channels" / f"{run}.mat", CFG["channels"]["hydrophones"])
    idx = list(range(len(CFG["channels"]["hydrophones"])))
    start = 12345
    y_ref = replay(x, 48000, idx, sub, start=start)
    y = replay_chunked(x, 48000, idx, sub, start=start, block=1000)   # block does not divide n
    assert y.shape == y_ref.shape
    np.testing.assert_allclose(y, y_ref, rtol=0, atol=1e-12 * np.max(np.abs(y_ref)))


@needs_data
@pytest.mark.parametrize("run, start", [("black", 575000), ("blue_1", 445000)])
def test_chunked_matches_library_where_delay_drift_needs_buffer(run, start, tx_short):
    # At these starts phi_hat drifts negative inside the window (buffer 9 / 3 samples at
    # fs_delay), so the output must be longer than signal + taps. Catches a missing buffer.
    from uwa_channels import replay
    from src.channel import load_channel_subset, load_channel_table
    from src.replay_chunked import replay_chunked
    from src.ssb import shift_up_for_channel

    ch = load_channel_table(ROOT / CFG["channels"]["noise_table"])[run]
    x, _ = shift_up_for_channel(tx_short, CFG, ch)
    sub = load_channel_subset(ROOT / "data" / "channels" / f"{run}.mat", [0, 1, 2, 3])
    y_ref = replay(x, 48000, [0, 1, 2, 3], sub, start=start)
    y = replay_chunked(x, 48000, [0, 1, 2, 3], sub, start=start, block=1000)
    assert y.shape == y_ref.shape
    np.testing.assert_allclose(y, y_ref, rtol=0, atol=1e-12 * np.max(np.abs(y_ref)))


@needs_data
def test_chunked_result_independent_of_block_size(tx_short):
    from src.channel import load_channel_subset, load_channel_table
    from src.replay_chunked import replay_chunked
    from src.ssb import shift_up_for_channel

    ch = load_channel_table(ROOT / CFG["channels"]["noise_table"])["blue_1"]
    x, _ = shift_up_for_channel(tx_short, CFG, ch)
    sub = load_channel_subset(ROOT / "data" / "channels" / "blue_1.mat", [0, 1, 2, 3])
    a = replay_chunked(x, 48000, [0, 1, 2, 3], sub, start=500, block=777)
    b = replay_chunked(x, 48000, [0, 1, 2, 3], sub, start=500, block=10 ** 7)
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12 * np.max(np.abs(b)))


def test_chunked_requires_explicit_start():
    from src.replay_chunked import replay_chunked
    with pytest.raises(ValueError, match="start"):
        replay_chunked(np.zeros(10), 48000, [0], {}, start=None)


def test_chunked_refuses_other_library_version(monkeypatch):
    # The wrapper mirrors replay() of one specific version; a different install must not be
    # silently assumed equivalent.
    import src.replay_chunked as rc
    monkeypatch.setattr(rc, "_installed_version", lambda: "0.11.0")
    with pytest.raises(RuntimeError, match="0.10.0"):
        rc.replay_chunked(np.zeros(10), 48000, [0], {}, start=0)
