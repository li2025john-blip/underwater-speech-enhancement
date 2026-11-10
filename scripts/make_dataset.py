"""Steps 3-9: build data/processed/{split}/ from the manifests.

  python scripts/make_dataset.py --split test_seen [--limit N] [--workers W]

Per example: clean target (3) -> chirp + gap (4) -> SSB up (5) -> replay + noise (6) ->
SSB down (7) -> chirp alignment + crop (8) -> save (9):
  {id}_rx.flac    M-channel received audio, cropped to the clean target
  {id}_gap.flac   M-channel noise-only segment (between chirp tail and speech; Wiener baseline)
  {utt}_clean.flac  clean target (one per utterance; the test SNR grid shares it)
  metadata.csv    one row per example (seed and every random choice recorded)

Example ids: {utt} for train/val, {utt}_snr{+d} for the test grid. Resumable: ids already in
metadata.csv are skipped. Never overwrites a file it has not recorded (raises instead).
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

MANIFEST = {"train": "train", "val": "val", "test_seen": "test", "test_unseen": "test"}
SPLITS = list(MANIFEST)
FIELDS = ["id", "utt_id", "split", "transcript", "speaker", "duration_s", "rx_path", "clean_path",
          "gap_path", "family", "channel", "noise_file", "hydrophones", "start", "start_s",
          "run_samples", "replay_samples", "fs_passband_hz", "f_shift_hz", "snr_requested_db",
          "snr_measured_db", "speech_power", "noise_power", "noise_alpha", "align_lag",
          "speech_start", "corr_peak", "align_fail", "truncated", "rx_gain", "seed",
          "uwa_channels_version", "elapsed_s"]


def example_id(utt_id, snr):
    """{utt} for random-SNR splits, {utt}_snr{+d} for a test-grid SNR (integer dB)."""
    if snr is None:
        return utt_id
    if float(snr) != int(snr):
        raise ValueError(f"grid SNR must be an integer dB value, got {snr}")
    return f"{utt_id}_snr{int(snr):+d}"


def example_jobs(split, rows, grid):
    """(manifest row, snr) per example: test splits use every grid SNR per utterance."""
    if split.startswith("test"):
        return [(r, s) for r in rows for s in grid]
    return [(r, None) for r in rows]


def pcm16_gain(x, max_peak):
    """Gain <= 1 that keeps |x| <= max_peak (1.0 when it already fits)."""
    peak = float(np.max(np.abs(x))) if np.size(x) else 0.0
    return 1.0 if peak <= max_peak else max_peak / peak


# --- one example (runs in worker processes) ------------------------------------------

_W = {}


def _init_worker(cfg, root):
    from src.preprocess import ensure_chirp_file
    _W.update(cfg=cfg, root=Path(root), chirp=ensure_chirp_file(Path(root) / cfg["chirp"]["file"], cfg))


def _make_example(job):
    import importlib.metadata

    from src.channel import simulate_example
    from src.preprocess import align_and_crop, assemble_tx, clean_target
    from src.ssb import shift_down_to_audio

    split, row, snr = job
    cfg, root, chirp = _W["cfg"], _W["root"], _W["chirp"]
    t0 = time.time()
    clean = clean_target(root / row["path"], cfg)
    tx, s0 = assemble_tx(clean, chirp, cfg)
    ex = simulate_example(tx, s0, len(clean), cfg, split, row["id"], snr, root)
    m = ex["meta"]
    rx16 = shift_down_to_audio(ex["r"], cfg, m["f_shift_hz"])
    al = align_and_crop(rx16, chirp, len(clean), cfg)
    gain = pcm16_gain(np.concatenate([al["rx"], al["gap"]]), cfg["audio"]["max_peak"])
    eid = example_id(row["id"], snr)
    meta = {
        **{k: m[k] for k in ("family", "channel", "noise_file", "hydrophones", "start", "start_s",
                             "run_samples", "replay_samples", "fs_passband_hz", "f_shift_hz",
                             "snr_requested_db", "snr_measured_db", "speech_power", "noise_power",
                             "noise_alpha", "seed")},
        "id": eid, "utt_id": row["id"], "split": split, "transcript": row["transcript"],
        "speaker": row["speaker"], "duration_s": len(clean) / cfg["audio"]["fs"],
        "rx_path": f"{eid}_rx.flac", "gap_path": f"{eid}_gap.flac", "clean_path": f"{row['id']}_clean.flac",
        "align_lag": al["lag"], "speech_start": al["speech_start"], "corr_peak": al["corr_peak"],
        "align_fail": al["fail"], "truncated": al["truncated"], "rx_gain": gain,
        "uwa_channels_version": importlib.metadata.version("uwa-channels"),
        "elapsed_s": round(time.time() - t0, 3),
    }
    return meta, clean, gain * al["rx"], gain * al["gap"]


# --- writer (main process) -------------------------------------------------------------

def _write_flac(path, x, cfg):
    tmp = path.with_name(path.name + ".partial")
    sf.write(tmp, x, cfg["audio"]["fs"], subtype=cfg["audio"]["subtype"], format="FLAC")
    os.replace(tmp, path)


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
    if meta_path.exists():
        with open(meta_path, newline="") as f:
            for m in csv.DictReader(f):
                done.add(m["id"])
                recorded.update((m["rx_path"], m["gap_path"], m["clean_path"]))
    todo = [(split, r, s) for r, s in jobs if example_id(r["id"], s) not in done]
    for _, r, s in todo:   # refuse before computing anything
        eid = example_id(r["id"], s)
        for name in (f"{eid}_rx.flac", f"{eid}_gap.flac", f"{r['id']}_clean.flac"):
            if (out / name).exists() and name not in recorded:
                raise FileExistsError(f"{out / name} exists but is not in metadata.csv; "
                                      "not overwriting (inspect or remove it deliberately)")
    if not todo:
        return 0

    new_file = not meta_path.exists()
    with open(meta_path, "a", newline="") as fmeta:
        w = csv.DictWriter(fmeta, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        if workers > 1:
            import multiprocessing as mp
            pool = mp.get_context("fork").Pool(workers, _init_worker, (cfg, str(root)))
            results = pool.imap(_make_example, todo)
        else:
            _init_worker(cfg, root)
            pool, results = None, map(_make_example, todo)
        try:
            for i, (meta, clean, rx, gap) in enumerate(results, 1):
                if meta["clean_path"] not in recorded:
                    _write_flac(out / meta["clean_path"], clean, cfg)
                _write_flac(out / meta["rx_path"], rx, cfg)
                _write_flac(out / meta["gap_path"], gap, cfg)
                w.writerow(meta)
                fmeta.flush()
                recorded.update((meta["rx_path"], meta["gap_path"], meta["clean_path"]))
                print(f"[{split} {i}/{len(todo)}] {meta['id']} {meta['channel']} snr {meta['snr_requested_db']:.1f} "
                      f"peak {meta['corr_peak']:.3f} {'FAIL ' if meta['align_fail'] else ''}{meta['elapsed_s']:.1f}s",
                      flush=True)
        finally:
            if pool is not None:
                pool.close()
                pool.join()
    return len(todo)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--split", required=True, choices=SPLITS)
    ap.add_argument("--limit", type=int, default=None, help="first N examples of the split")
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
