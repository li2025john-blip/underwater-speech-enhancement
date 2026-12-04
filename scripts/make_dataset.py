"""Steps 3-9: build data/processed/{split}/ from the manifests.

  python scripts/make_dataset.py --split test_seen [--limit N] [--workers W]

Per example: clean target (3) -> chirp + gap (4) -> SSB up (5) -> replay + noise (6) ->
SSB down (7) -> chirp alignment + crop (8) -> save (9):
  {id}_rx.flac    M-channel received audio, cropped to the clean target
  {id}_gap.flac   M-channel noise-only segment (between chirp tail and speech; Wiener baseline)
  {id}_chirp.flac M-channel received chirp + multipath tail (chirp + alignment.gap_guard_s from the
                  detected lag; ends where _gap starts), same rx_gain as _rx/_gap
  {utt}_clean.flac  clean target (one per utterance; the test SNR grid shares it)
  metadata.csv    one row per example (seed and every random choice recorded)

Example ids: {utt} for train/val, {utt}_snr{+d} for the test grid (one channel draw and noise
realization per utterance, shared by its grid SNRs). Resumable: ids already in metadata.csv
are skipped. Never overwrites a file it has not recorded (raises instead).
Deterministic per example (seeded by hash), so parallel output equals serial output.
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MANIFEST = {"train": "train", "val": "val", "test_seen": "test", "test_unseen": "test",
            "test_unseen_pink": "test"}     # post-freeze (user 2026-12-04): pink_1, channels.extra_test_splits
SPLITS = list(MANIFEST)
FIELDS = ["id", "utt_id", "split", "transcript", "speaker", "duration_s", "rx_path", "clean_path",
          "gap_path", "family", "channel", "noise_file", "hydrophones", "start", "start_s",
          "run_samples", "replay_samples", "fs_passband_hz", "f_shift_hz", "snr_requested_db",
          "snr_measured_db", "speech_power", "noise_power", "noise_alpha", "align_lag",
          "speech_start", "corr_peak", "align_fail", "truncated", "align_residual_samples",
          "snr_audio_db", "rx_gain", "seed",
          "uwa_channels_version", "elapsed_s",
          # P0 (final report): appended last so the original columns keep their positions
          "chirp_path", "chirp_peak", "chirp_clipped"]
# The run is `channel`. Whether an example sampled the P0+ extended run pool is fixed by config +
# manifests (train_extra.csv batch >= channels.extra_train_runs_from_batch), not a column, so P0+
# rows append under the header P0 wrote.


def split_flags(cfg, split):
    """Per-split metadata flags (channels.extra_test_splits), e.g. test_unseen_pink: the saved gap holds
    chirp echoes (pink_1 delay spread 200 ms > alignment.gap_guard_s)."""
    extra = (cfg["channels"].get("extra_test_splits") or {}).get(split) or {}
    return {k: bool(extra[k]) for k in ("gap_chirp_echo_contaminated",) if k in extra}


def fields_for(cfg, split):
    return FIELDS + list(split_flags(cfg, split))


def example_id(utt_id, snr):
    """{utt} for random-SNR splits, {utt}_snr{+d} for a test-grid SNR (integer dB)."""
    if snr is None:
        return utt_id
    if float(snr) != int(snr):
        raise ValueError(f"grid SNR must be an integer dB value, got {snr}")
    return f"{utt_id}_snr{int(snr):+d}"


def example_jobs(split, rows, grid):
    """One job per utterance: (row, snrs). Test splits mix one channel draw at every grid SNR;
    train/val have one example with the SNR drawn from the example's seed ([None])."""
    if split.startswith("test"):
        return [(r, list(grid)) for r in rows]
    return [(r, [None]) for r in rows]


def pcm16_gain(x, max_peak):
    """Gain <= 1 that keeps |x| <= max_peak (1.0 when it already fits)."""
    peak = float(np.max(np.abs(x))) if np.size(x) else 0.0
    return 1.0 if peak <= max_peak else max_peak / peak


# --- one example (runs in worker processes) ------------------------------------------

_W = {}


def _init_worker(cfg, root, single_thread=False):
    from src.preprocess import ensure_chirp_file
    if single_thread:
        # Belt and braces with the spawn environment (make_pool): a worker started after the
        # parent restored its env still gets 1-thread BLAS, so output never depends on it.
        os.environ.update({k: "1" for k in _THREAD_VARS})
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    _W.update(cfg=cfg, root=Path(root), chirp=ensure_chirp_file(Path(root) / cfg["chirp"]["file"], cfg),
              extra_ids=extended_pool_ids(cfg, root))


def extended_pool_ids(cfg, root):
    """Utterance ids that sample channels from the extended run pool (src.channel.train_run_pool):
    manifests/train_extra.csv rows with batch >= channels.extra_train_runs_from_batch."""
    p = Path(root) / cfg["paths"]["manifests"] / "train_extra.csv"
    first = cfg["channels"].get("extra_train_runs_from_batch")
    if first is None or not p.exists():
        return frozenset()
    with open(p, newline="") as f:
        return frozenset(r["id"] for r in csv.DictReader(f) if int(r["batch"]) >= int(first))


def _make_utterance(job):
    """All examples of one utterance: one channel draw + noise realization, mixed per SNR."""
    import importlib.metadata

    from src.channel import mix_at_snr, simulate_channel, train_run_pool
    from src.preprocess import align_and_crop, assemble_tx, clean_target

    split, row, snrs = job
    cfg, root, chirp = _W["cfg"], _W["root"], _W["chirp"]
    t0 = time.time()
    clean = clean_target(root / row["path"], cfg)
    tx, s0 = assemble_tx(clean, chirp, cfg)
    runs, _ = train_run_pool(cfg, split, row["id"], _W["extra_ids"])
    sim = simulate_channel(tx, s0, len(clean), cfg, split, row["id"], root, runs=runs)
    t_sim = time.time() - t0
    version = importlib.metadata.version("uwa-channels")
    out = []
    for snr in snrs:
        t1 = time.time()
        mix = mix_at_snr(sim, sim["meta"]["snr_random_db"] if snr is None else snr, cfg)
        m = mix["meta"]
        al = align_and_crop(mix["r16"], chirp, len(clean), cfg)
        # gain from rx + gap only (as before P0), so saving the chirp cannot change _rx/_gap
        gain = pcm16_gain(np.concatenate([al["rx"], al["gap"]]), cfg["audio"]["max_peak"])
        chirp_rx = gain * al["chirp"]
        chirp_peak = float(np.max(np.abs(chirp_rx))) if chirp_rx.size else 0.0
        eid = example_id(row["id"], snr)
        meta = {
            **{k: m[k] for k in ("family", "channel", "noise_file", "hydrophones", "start", "start_s",
                                 "run_samples", "replay_samples", "fs_passband_hz", "f_shift_hz",
                                 "snr_requested_db", "snr_measured_db", "snr_audio_db", "speech_power",
                                 "noise_power", "noise_alpha", "seed", "align_residual_samples")},
            "id": eid, "utt_id": row["id"], "split": split, "transcript": row["transcript"],
            "speaker": row["speaker"], "duration_s": len(clean) / cfg["audio"]["fs"],
            "rx_path": f"{eid}_rx.flac", "gap_path": f"{eid}_gap.flac", "clean_path": f"{row['id']}_clean.flac",
            "align_lag": al["lag"], "speech_start": al["speech_start"], "corr_peak": al["corr_peak"],
            "align_fail": al["fail"], "truncated": al["truncated"], "rx_gain": gain,
            "uwa_channels_version": version,
            # channel simulation is shared by the utterance's examples: charge it evenly
            "elapsed_s": round(t_sim / len(snrs) + time.time() - t1, 3),
            "chirp_path": f"{eid}_chirp.flac", "chirp_peak": round(chirp_peak, 6),
            # PCM_16 would clip it (soundfile clips silently); flagged, never rescaled separately
            "chirp_clipped": bool(chirp_peak >= 1.0),
            **split_flags(cfg, split),
        }
        out.append((meta, clean, gain * al["rx"], gain * al["gap"], chirp_rx))
    return out


_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def make_pool(cfg, root, workers):
    """Spawn-context ProcessPoolExecutor whose workers run OMP/MKL/OPENBLAS threads = 1.

    The variables must be in a worker's environment before it imports numpy (BLAS sizes its
    thread pool at load): fork would inherit the parent's already-initialized 24-thread pools.
    They are set while the executor starts its workers, and each worker also applies
    threadpool_limits(1) in its initializer. A worker that dies (e.g. OOM-killed) makes the
    executor raise BrokenProcessPool instead of hanging (multiprocessing.Pool loses the task).
    """
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    saved = {k: os.environ.get(k) for k in _THREAD_VARS}
    os.environ.update({k: "1" for k in _THREAD_VARS})
    try:
        return ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"),
                                   initializer=_init_worker, initargs=(cfg, str(root), True))
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# --- writer (main process) -------------------------------------------------------------

def _write_flac(path, x, cfg):
    tmp = path.with_name(path.name + ".partial")
    sf.write(tmp, x, cfg["audio"]["fs"], subtype=cfg["audio"]["subtype"], format="FLAC")
    os.replace(tmp, path)


def repair_metadata(meta_path):
    """Drop a partly written last row (a crash during w.writerow) so resume sees only whole rows.

    Every row ends with a line terminator, written last, so a file not ending in "\n" ends in a
    partial row (or a partial header). Truncate back to the last complete line. Returns None if the
    file was intact, else the id of the dropped row ("" if the id itself is incomplete). Raises
    ValueError if a complete row has the wrong number of fields (corruption we don't understand).
    """
    raw = Path(meta_path).read_bytes()
    dropped = None
    if raw and not raw.endswith(b"\n"):
        keep = raw.rfind(b"\n") + 1
        tail = raw[keep:].decode(errors="replace")
        dropped = tail.split(",", 1)[0] if keep and "," in tail else ""
        with open(meta_path, "r+b") as f:
            f.truncate(keep)
        print(f"metadata: dropped partly written last row {tail[:80]!r}", flush=True)
        raw = raw[:keep]
    rows = list(csv.reader(raw.decode().splitlines()))
    for i, r in enumerate(rows[1:], start=2):
        if len(r) != len(rows[0]):
            raise ValueError(f"{meta_path} line {i}: {len(r)} fields, header has {len(rows[0])}")
    return dropped


def run_split(split, cfg, root, out_root, limit=None, workers=1):
    """Generate (or resume) one split. Returns the number of new examples written."""
    if split not in MANIFEST:
        raise ValueError(f"unknown split {split!r}")
    root, out = Path(root), Path(out_root) / split
    out.mkdir(parents=True, exist_ok=True)
    with open(root / cfg["paths"]["manifests"] / f"{MANIFEST[split]}.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    jobs = example_jobs(split, rows, cfg["snr"]["test_grid_db"])[:limit]

    meta_path = out / "metadata.csv"
    done, recorded = set(), set()
    dropped = repair_metadata(meta_path) if meta_path.exists() else None
    if dropped:   # its FLACs were written (atomically) before the row: regenerating may replace them
        utt = dropped.split("_snr", 1)[0]
        recorded.update((f"{dropped}_rx.flac", f"{dropped}_gap.flac", f"{dropped}_chirp.flac",
                         f"{utt}_clean.flac"))
    if meta_path.exists() and meta_path.stat().st_size:
        with open(meta_path, newline="") as f:
            header = next(csv.reader(f), None)
        fields = fields_for(cfg, split)
        if header is not None and header != fields:
            raise ValueError(f"{meta_path} header differs from FIELDS (added {sorted(set(fields) - set(header))}, "
                             f"missing {sorted(set(header) - set(fields))}); not appending")
    if meta_path.exists():
        with open(meta_path, newline="") as f:
            for m in csv.DictReader(f):
                done.add(m["id"])
                recorded.update((m["rx_path"], m["gap_path"], m["clean_path"]))
                if m.get("chirp_path"):
                    recorded.add(m["chirp_path"])
    todo = []
    for r, snrs in jobs:
        missing = [x for x in snrs if example_id(r["id"], x) not in done]
        if missing:
            todo.append((split, r, missing))
    for _, r, snrs in todo:   # refuse before computing anything
        names = [f"{example_id(r['id'], x)}_{kind}.flac" for x in snrs for kind in ("rx", "gap", "chirp")]
        for name in names + [f"{r['id']}_clean.flac"]:
            if (out / name).exists() and name not in recorded:
                raise FileExistsError(f"{out / name} exists but is not in metadata.csv; "
                                      "not overwriting (inspect or remove it deliberately)")
    if not todo:
        return 0

    new_file = not meta_path.exists() or meta_path.stat().st_size == 0
    with open(meta_path, "a", newline="") as fmeta:
        w = csv.DictWriter(fmeta, fieldnames=fields_for(cfg, split))
        if new_file:
            w.writeheader()
        if workers > 1:
            pool = make_pool(cfg, root, workers)
            results = pool.map(_make_utterance, todo)      # ordered; raises if a worker dies
        else:
            # Same single-threaded BLAS as the workers, so serial output equals parallel output
            # bit for bit (multithreaded BLAS reductions round differently in the last bit).
            from threadpoolctl import threadpool_limits
            limiter = threadpool_limits(limits=1)
            _init_worker(cfg, root)
            pool, results = None, map(_make_utterance, todo)
        try:
            n = 0
            for examples in results:
                for meta, clean, rx, gap, chirp_rx in examples:
                    n += 1
                    if meta["clean_path"] not in recorded:
                        _write_flac(out / meta["clean_path"], clean, cfg)
                    _write_flac(out / meta["rx_path"], rx, cfg)
                    _write_flac(out / meta["gap_path"], gap, cfg)
                    _write_flac(out / meta["chirp_path"], chirp_rx, cfg)
                    w.writerow(meta)
                    fmeta.flush()
                    recorded.update((meta["rx_path"], meta["gap_path"], meta["clean_path"],
                                     meta["chirp_path"]))
                    print(f"[{split} {n}] {meta['id']} {meta['channel']} snr {meta['snr_requested_db']:.1f} "
                          f"peak {meta['corr_peak']:.3f} resid {meta['align_residual_samples']} "
                          f"{'FAIL ' if meta['align_fail'] else ''}{meta['elapsed_s']:.1f}s", flush=True)
        except BaseException:
            if pool is not None:     # stop now: drop queued utterances instead of computing them
                pool.shutdown(wait=False, cancel_futures=True)
                pool = None
            raise
        finally:
            if pool is not None:
                pool.shutdown()
            elif workers <= 1:
                limiter.restore_original_limits()
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--split", required=True, choices=SPLITS)
    ap.add_argument("--limit", type=int, default=None,
                    help="first N utterances of the split (test: N x len(grid) examples)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--config", default=ROOT / "configs/data.yaml")
    ap.add_argument("--out", default=None, help="output root (default: paths.processed)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    workers = args.workers or cfg["generation"]["workers"]
    out = Path(args.out) if args.out else ROOT / cfg["paths"]["processed"]
    n = run_split(args.split, cfg, ROOT, out, args.limit, workers)
    print(f"{args.split}: {n} new examples")


if __name__ == "__main__":
    main()
