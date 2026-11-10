"""Step 9 checks: example ids, job lists, PCM_16 headroom, and the on-disk dataset writer.

Integration tests write a couple of real examples into a tmp dir (skipped without channel data).
"""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_dataset import example_id, example_jobs, pcm16_gain, run_split  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "configs" / "data.yaml"))
needs_data = pytest.mark.skipif(not (ROOT / "data" / "channels" / "black.mat").exists(),
                                reason="channel files not downloaded")


@pytest.mark.parametrize("snr, expected", [(None, "u1"), (-5, "u1_snr-5"), (10, "u1_snr+10"),
                                           (10.0, "u1_snr+10"), (0, "u1_snr+0")])
def test_example_id(snr, expected):
    assert example_id("u1", snr) == expected


def test_example_id_rejects_fractional_snr():
    with pytest.raises(ValueError):
        example_id("u1", 2.5)


def test_example_jobs_test_split_is_utterance_by_grid():
    rows = [{"id": "a"}, {"id": "b"}]
    jobs = example_jobs("test_seen", rows, [-5, 0, 10, 20])
    assert [(r["id"], s) for r, s in jobs] == [("a", -5), ("a", 0), ("a", 10), ("a", 20),
                                               ("b", -5), ("b", 0), ("b", 10), ("b", 20)]


def test_example_jobs_train_has_random_snr():
    rows = [{"id": "a"}, {"id": "b"}]
    assert [(r["id"], s) for r, s in example_jobs("train", rows, [-5, 0])] == [("a", None), ("b", None)]


@pytest.mark.parametrize("peak, expected", [(1.5, 0.66), (0.5, 1.0), (0.99, 1.0)])
def test_pcm16_gain(peak, expected):
    x = np.zeros((100, 2))
    x[3, 1] = -peak
    assert pcm16_gain(x, 0.99) == pytest.approx(expected)


# --- integration -----------------------------------------------------------------

def read_meta(d):
    with open(d / "metadata.csv", newline="") as f:
        return list(csv.DictReader(f))


REQUIRED = ["id", "utt_id", "split", "transcript", "rx_path", "clean_path", "gap_path", "family",
            "channel", "noise_file", "hydrophones", "start", "start_s", "snr_requested_db",
            "snr_measured_db", "f_shift_hz", "align_lag", "corr_peak", "align_fail", "truncated",
            "rx_gain", "seed", "uwa_channels_version"]


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    out = tmp_path_factory.mktemp("processed")
    run_split("test_seen", CFG, ROOT, out, limit=2, workers=1)
    return out


@needs_data
def test_files_and_metadata(generated):
    d = generated / "test_seen"
    meta = read_meta(d)
    assert [m["id"] for m in meta] == ["1089-134686-0000_snr-5", "1089-134686-0000_snr+0"]
    assert set(REQUIRED) <= set(meta[0])
    for m in meta:
        rx, fs = sf.read(d / m["rx_path"])
        clean, fs_c = sf.read(d / m["clean_path"])
        gap, _ = sf.read(d / m["gap_path"])
        info = sf.info(d / m["rx_path"])
        assert info.subtype == "PCM_16" and fs == fs_c == 16000
        assert rx.shape == (len(clean), 4) and gap.ndim == 2 and gap.shape[1] == 4
        assert m["hydrophones"] == "0;1;2;3"
        assert abs(float(m["snr_measured_db"]) - float(m["snr_requested_db"])) < 0.05
    assert meta[0]["clean_path"] == meta[1]["clean_path"]   # one clean file per utterance


@needs_data
def test_resume_skips_existing_and_adds_new(generated):
    d = generated / "test_seen"
    mtimes = {p.name: p.stat().st_mtime_ns for p in d.glob("*.flac")}
    run_split("test_seen", CFG, ROOT, generated, limit=3, workers=1)
    meta = read_meta(d)
    assert [m["id"] for m in meta][-1] == "1089-134686-0000_snr+10" and len(meta) == 3
    for name, t in mtimes.items():
        assert (d / name).stat().st_mtime_ns == t           # nothing rewritten


@needs_data
def test_refuses_to_overwrite_unrecorded_file(tmp_path):
    d = tmp_path / "test_seen"
    d.mkdir()
    (d / "1089-134686-0000_snr-5_rx.flac").write_bytes(b"not ours")
    with pytest.raises(FileExistsError):
        run_split("test_seen", CFG, ROOT, tmp_path, limit=1, workers=1)
    assert (d / "1089-134686-0000_snr-5_rx.flac").read_bytes() == b"not ours"


@needs_data
def test_parallel_equals_serial(generated, tmp_path):
    run_split("test_seen", CFG, ROOT, tmp_path, limit=2, workers=2)
    a, b = read_meta(generated / "test_seen")[:2], read_meta(tmp_path / "test_seen")
    drop = {"elapsed_s"}
    assert [{k: v for k, v in m.items() if k not in drop} for m in a] == \
           [{k: v for k, v in m.items() if k not in drop} for m in b]
    for m in b:
        np.testing.assert_array_equal(sf.read(generated / "test_seen" / m["rx_path"])[0],
                                      sf.read(tmp_path / "test_seen" / m["rx_path"])[0])
