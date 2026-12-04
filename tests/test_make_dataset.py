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
from make_dataset import example_id, example_jobs, make_pool, pcm16_gain, run_split  # noqa: E402
import make_dataset as md  # noqa: E402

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


def test_example_jobs_test_split_is_one_job_per_utterance_with_grid():
    rows = [{"id": "a"}, {"id": "b"}]
    jobs = example_jobs("test_seen", rows, [-5, 0, 10, 20])
    assert [(r["id"], s) for r, s in jobs] == [("a", [-5, 0, 10, 20]), ("b", [-5, 0, 10, 20])]


def test_example_jobs_train_has_random_snr():
    rows = [{"id": "a"}, {"id": "b"}]
    assert [(r["id"], s) for r, s in example_jobs("train", rows, [-5, 0])] == [("a", [None]), ("b", [None])]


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
            "snr_measured_db", "snr_audio_db", "f_shift_hz", "align_lag", "corr_peak", "align_fail",
            "truncated", "align_residual_samples", "rx_gain", "seed", "uwa_channels_version"]
UTT = "1089-134686-0000"
GRID_IDS = [f"{UTT}_snr{s:+d}" for s in CFG["snr"]["test_grid_db"]]


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    out = tmp_path_factory.mktemp("processed")
    run_split("test_seen", CFG, ROOT, out, limit=1, workers=1)   # 1 utterance = 4 grid examples
    return out


@needs_data
def test_files_and_metadata(generated):
    d = generated / "test_seen"
    meta = read_meta(d)
    assert [m["id"] for m in meta] == GRID_IDS
    assert set(REQUIRED) <= set(meta[0])
    for m in meta:
        rx, fs = sf.read(d / m["rx_path"])
        clean, fs_c = sf.read(d / m["clean_path"])
        gap, _ = sf.read(d / m["gap_path"])
        chirp, _ = sf.read(d / m["chirp_path"])
        n_chirp = round(CFG["chirp"]["duration_s"] * 16000) + round(CFG["alignment"]["gap_guard_s"] * 16000)
        assert chirp.shape == (n_chirp, 4) and m["chirp_clipped"] == "False"
        assert float(m["chirp_peak"]) == pytest.approx(np.max(np.abs(chirp)), abs=1e-4)
        assert sf.info(d / m["rx_path"]).subtype == "PCM_16" and fs == fs_c == 16000
        assert rx.shape == (len(clean), 4) and gap.ndim == 2 and gap.shape[1] == 4
        assert m["hydrophones"] == "0;1;2;3"
        assert abs(float(m["snr_measured_db"]) - float(m["snr_requested_db"])) < 0.05
    assert len({m["clean_path"] for m in meta}) == 1          # one clean file per utterance
    shared = ("seed", "family", "channel", "noise_file", "start", "align_residual_samples")
    assert len({tuple(m[k] for k in shared) for m in meta}) == 1   # SNR-independent channel draw


@needs_data
def test_resume_writes_only_missing_snrs(generated):
    d = generated / "test_seen"
    meta = read_meta(d)
    lost = meta[2]                                              # simulate a crash: drop one id
    for k in ("rx_path", "gap_path", "chirp_path"):
        (d / lost[k]).unlink()
    with open(d / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(m for m in meta if m["id"] != lost["id"])
    mtimes = {p.name: p.stat().st_mtime_ns for p in d.glob("*.flac")}
    run_split("test_seen", CFG, ROOT, generated, limit=1, workers=1)
    after = read_meta(d)
    assert sorted(m["id"] for m in after) == sorted(GRID_IDS)
    redone = next(m for m in after if m["id"] == lost["id"])
    assert {k: v for k, v in redone.items() if k != "elapsed_s"} == {k: v for k, v in lost.items() if k != "elapsed_s"}
    for name, t in mtimes.items():
        assert (d / name).stat().st_mtime_ns == t               # nothing else rewritten


@needs_data
def test_refuses_to_overwrite_unrecorded_file(tmp_path):
    d = tmp_path / "test_seen"
    d.mkdir()
    (d / f"{GRID_IDS[0]}_rx.flac").write_bytes(b"not ours")
    with pytest.raises(FileExistsError):
        run_split("test_seen", CFG, ROOT, tmp_path, limit=1, workers=1)
    assert (d / f"{GRID_IDS[0]}_rx.flac").read_bytes() == b"not ours"


@needs_data
def test_parallel_equals_serial(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    run_split("val", CFG, ROOT, a, limit=2, workers=1)
    run_split("val", CFG, ROOT, b, limit=2, workers=2)
    ma, mb = read_meta(a / "val"), read_meta(b / "val")
    strip = lambda ms: [{k: v for k, v in m.items() if k != "elapsed_s"} for m in ms]
    assert strip(ma) == strip(mb)
    for m in mb:
        np.testing.assert_array_equal(sf.read(a / "val" / m["rx_path"])[0], sf.read(b / "val" / m["rx_path"])[0])


def test_worker_blas_threads_is_one():
    # Catches: fork-context workers (inherit the parent's 24-thread OpenBLAS pools) or env vars
    # set too late (after numpy is imported in the worker).
    sys.path.insert(0, str(ROOT / "tests"))
    from _pool_helpers import blas_threads
    import numpy  # noqa: F401  (parent has initialized BLAS with its default thread count)
    pool = make_pool(CFG, ROOT, 2)
    try:
        assert list(pool.map(blas_threads, range(4))) == [[1]] * 4
    finally:
        pool.shutdown()


def test_killed_worker_raises_instead_of_hanging():
    # Final review: an OOM-killed worker made multiprocessing.Pool.imap wait forever.
    import subprocess
    code = ("import sys; sys.path[:0] = ['scripts', 'tests', '.']\n"
            "import yaml\n"
            "from make_dataset import make_pool\n"
            "from _pool_helpers import die\n"
            "if __name__ == '__main__':\n"
            "    pool = make_pool(yaml.safe_load(open('configs/data.yaml')), '.', 2)\n"
            "    try:\n"
            "        list(pool.map(die, range(2)))\n"
            "    except Exception as e:\n"
            "        print('RAISED', type(e).__name__)\n"
            "    finally:\n"
            "        pool.shutdown(wait=False, cancel_futures=True)\n")
    script = ROOT / ".superpowers" / "kill_probe.py"
    script.parent.mkdir(exist_ok=True)
    script.write_text(code)
    out = subprocess.run([sys.executable, str(script)], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert "RAISED BrokenProcessPool" in out.stdout, out.stdout + out.stderr


@needs_data
def test_writer_error_stops_without_computing_the_rest(tmp_path, monkeypatch):
    # Final review: on a writer exception, close()+join() waited for every queued utterance.
    import time
    import make_dataset
    t0 = time.time()
    run_split("val", CFG, ROOT, tmp_path / "full", limit=8, workers=2)
    full = time.time() - t0

    calls = {"n": 0}
    real = make_dataset._write_flac

    def failing(path, x, cfg):
        calls["n"] += 1
        if calls["n"] > 4:                  # first example's 4 files (clean, rx, gap, chirp), then "disk full"
            raise OSError("disk full")
        real(path, x, cfg)
    monkeypatch.setattr(make_dataset, "_write_flac", failing)
    t0 = time.time()
    with pytest.raises(OSError, match="disk full"):
        run_split("val", CFG, ROOT, tmp_path / "fail", limit=8, workers=2)
    assert time.time() - t0 < 0.7 * full, (time.time() - t0, full)


# --- partly written last metadata row (crash mid-append) ------------------------------------

def _write_meta(path, text):
    path.write_bytes(text.encode())


def test_repair_metadata_leaves_intact_file_alone(tmp_path):
    from make_dataset import repair_metadata
    p = tmp_path / "metadata.csv"
    _write_meta(p, "id,utt_id,x\r\na_snr+0,a,1\r\nb_snr+0,b,2\r\n")
    assert repair_metadata(p) is None
    assert p.read_bytes() == b"id,utt_id,x\r\na_snr+0,a,1\r\nb_snr+0,b,2\r\n"


def test_repair_metadata_truncates_partial_last_row(tmp_path):
    # Catches: resume reading the partial row as a done example (its missing fields parse as
    # empty/None), or appending the next row onto the end of the partial line.
    from make_dataset import repair_metadata
    p = tmp_path / "metadata.csv"
    _write_meta(p, "id,utt_id,x\r\na_snr+0,a,1\r\nb_snr+5,b")
    assert repair_metadata(p) == "b_snr+5"
    assert p.read_bytes() == b"id,utt_id,x\r\na_snr+0,a,1\r\n"


def test_repair_metadata_partial_id_is_unknown(tmp_path):
    from make_dataset import repair_metadata
    p = tmp_path / "metadata.csv"
    _write_meta(p, "id,utt_id,x\r\na_snr+0,a,1\r\nb_sn")
    assert repair_metadata(p) == ""            # truncated, but the id itself is incomplete
    assert p.read_bytes() == b"id,utt_id,x\r\na_snr+0,a,1\r\n"


def test_repair_metadata_partial_header_empties_file(tmp_path):
    from make_dataset import repair_metadata
    p = tmp_path / "metadata.csv"
    _write_meta(p, "id,utt_id,x")
    assert repair_metadata(p) == ""
    assert p.read_bytes() == b""


def test_repair_metadata_rejects_complete_row_with_wrong_field_count(tmp_path):
    # A complete line with the wrong number of fields is corruption we do not understand: stop.
    from make_dataset import repair_metadata
    p = tmp_path / "metadata.csv"
    _write_meta(p, "id,utt_id,x\r\na_snr+0,a\r\n")
    with pytest.raises(ValueError):
        repair_metadata(p)


@needs_data
def test_resume_after_partial_last_row(tmp_path):
    # Crash in the middle of w.writerow(): FLACs of the last example are on disk, its metadata row
    # is cut short. Resume must drop the partial row, regenerate that example (overwriting only its
    # own files), and leave a metadata.csv whose every row is complete.
    run_split("test_seen", CFG, ROOT, tmp_path, limit=1, workers=1)
    d = tmp_path / "test_seen"
    meta = read_meta(d)
    raw = (d / "metadata.csv").read_bytes()
    last_line_start = raw.rstrip(b"\r\n").rfind(b"\n") + 1
    (d / "metadata.csv").write_bytes(raw[:last_line_start + 40])   # keep id + a few fields
    run_split("test_seen", CFG, ROOT, tmp_path, limit=1, workers=1)
    after = read_meta(d)
    assert [m["id"] for m in after] == GRID_IDS
    assert all(None not in m and None not in m.values() for m in after)   # no short/long rows
    strip = lambda m: {k: v for k, v in m.items() if k != "elapsed_s"}
    assert strip(after[-1]) == strip(meta[-1])


# --- post-freeze (user 2026-12-04): test_unseen_pink, a second held-out test split on pink_1 ----------

def _pink_cfg():
    return {"channels": {"held_out_families": ["black", "pink"], "train_families": ["purple"],
                         "runs": {"purple": ["purple_3"], "black": ["black"], "pink": []},
                         "extra_test_splits": {"test_unseen_pink": {"runs": {"pink": ["pink_1"]},
                                                                    "gap_chirp_echo_contaminated": True}}}}


def test_pink_split_uses_test_manifest_and_whole_run():
    from src.channel import split_window
    assert md.MANIFEST["test_unseen_pink"] == "test" and "test_unseen_pink" in md.SPLITS
    assert split_window("test_unseen_pink", 1000, 0.7) == (0, 1000)


def test_pink_split_families_and_runs_and_existing_splits_unchanged():
    from src.channel import split_families_runs
    cfg = _pink_cfg()
    assert split_families_runs(cfg, "test_unseen_pink", None) == (["pink"], {"pink": ["pink_1"]})
    c = cfg["channels"]
    assert split_families_runs(cfg, "test_unseen", None) == (c["held_out_families"], c["runs"])
    assert split_families_runs(cfg, "train", {"x": ["y"]}) == (c["train_families"], {"x": ["y"]})


def test_pink_split_fields_add_gap_flag_only_there():
    cfg = _pink_cfg()
    assert md.fields_for(cfg, "test_unseen_pink") == md.FIELDS + ["gap_chirp_echo_contaminated"]
    assert md.fields_for(cfg, "test_unseen") == md.FIELDS
    assert md.split_flags(cfg, "test_unseen_pink") == {"gap_chirp_echo_contaminated": True}
    assert md.split_flags(cfg, "test_seen") == {}
