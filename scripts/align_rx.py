"""Write per-utterance aligned 4-channel received audio (whisper_lora_cbf_2k input; user 2026-12-04).

Exactly the alignment demucs_m4_aligned uses (scripts/baselines.py): rx read with soundfile's default
float64, then src.enhance.align_channels(rx, fs, cfg["baselines"]["align"]) (integer lag + one complex
phase per hydrophone onto hydrophone 0; hydrophone 0 unchanged), rounded to 16-bit FLAC (as _rx.flac).

    python scripts/align_rx.py --data data/processed --splits train val --outputs data/scratch/aligned4
    -> {outputs}/{split}/{id}.flac  (T, 4) int16; existing files are skipped.
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.enhance import align_channels  # noqa: E402


def _one(args):
    src, dst, ac, fs = args
    rx = sf.read(src)[0]
    q = np.round(align_channels(rx, fs, ac) * 32768)
    clipped = int(np.sum((q > 32767) | (q < -32768)))
    sf.write(dst, np.clip(q, -32768, 32767).astype(np.int16), fs, subtype="PCM_16")
    return clipped


def align_split(data_root, split, out_root, ac, fs, workers=6):
    d, out = Path(data_root) / split, Path(out_root) / split
    out.mkdir(parents=True, exist_ok=True)
    with open(d / "metadata.csv", newline="") as f:
        meta = list(csv.DictReader(f))
    jobs = [(d / m["rx_path"], out / f"{m['id']}.flac", ac, fs) for m in meta if not (out / f"{m['id']}.flac").exists()]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            clipped = list(ex.map(_one, jobs, chunksize=8))
    else:
        clipped = [_one(j) for j in jobs]
    return {"written": len(jobs), "skipped": len(meta) - len(jobs), "clipped_samples": int(sum(clipped))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs" / "data.yaml"))
    for split in a.splits:
        r = align_split(ROOT / a.data, split, ROOT / a.outputs, cfg["baselines"]["align"], cfg["audio"]["fs"], a.workers)
        print(f"{split}: {r}", flush=True)


if __name__ == "__main__":
    main()
