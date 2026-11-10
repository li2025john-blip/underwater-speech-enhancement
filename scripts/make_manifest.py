"""Step 2: utterance manifests -> manifests/{split}.csv.

For each split, parse every *.trans.txt in the configured LibriSpeech subset,
get durations with soundfile.info, keep utterances within the duration bounds,
and sample `size` of them without replacement with a seeded RNG.
Columns: id, path, transcript, speaker, duration.

    python scripts/make_manifest.py              # all splits in config
    python scripts/make_manifest.py val test     # only some
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["id", "path", "transcript", "speaker", "duration"]


def read_subset(subset_dir):
    """All utterances of a LibriSpeech subset, sorted by id (deterministic order)."""
    rows = []
    for trans in sorted(subset_dir.glob("*/*/*.trans.txt")):
        for line in trans.read_text().splitlines():
            uid, text = line.strip().split(" ", 1)
            audio = trans.parent / f"{uid}.flac"
            rows.append({
                "id": uid,
                "path": str(audio.relative_to(ROOT)),
                "transcript": text,
                "speaker": uid.split("-")[0],
                "duration": sf.info(str(audio)).duration,
            })
    rows.sort(key=lambda r: r["id"])
    return rows


def sample(rows, size, lo, hi, seed, split_index):
    keep = [r for r in rows if lo <= r["duration"] <= hi]
    if len(keep) < size:
        sys.exit(f"only {len(keep)} utterances in [{lo}, {hi}] s, need {size}")
    # Independent, reproducible stream per split.
    rng = np.random.default_rng([seed, split_index])
    idx = np.sort(rng.choice(len(keep), size=size, replace=False))
    return keep, [keep[i] for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("splits", nargs="*")
    ap.add_argument("--config", default=ROOT / "configs/data.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    all_splits = list(cfg["splits"])
    splits = args.splits or all_splits
    lo = cfg["utterances"]["min_duration_s"]
    hi = cfg["utterances"]["max_duration_s"]
    out_dir = ROOT / cfg["paths"]["manifests"]
    out_dir.mkdir(exist_ok=True)

    for split in splits:
        spec = cfg["splits"][split]
        subset_dir = ROOT / cfg["paths"]["librispeech"] / spec["subset"]
        if not subset_dir.is_dir():
            sys.exit(f"{subset_dir} not found")
        rows = read_subset(subset_dir)
        keep, chosen = sample(rows, spec["size"], lo, hi, cfg["seed"], all_splits.index(split))
        with open(out_dir / f"{split}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for r in chosen:
                w.writerow({**r, "duration": f"{r['duration']:.4f}"})
        d = np.array([r["duration"] for r in chosen])
        print(f"{split:6s} {spec['subset']:16s} {len(rows):6d} utts, {len(keep):6d} in "
              f"[{lo:g},{hi:g}] s -> {len(chosen)} sampled; speakers={len({r['speaker'] for r in chosen})}; "
              f"dur mean={d.mean():.2f} min={d.min():.2f} max={d.max():.2f}; total={d.sum() / 3600:.2f} h")

    # Speaker-disjointness across all manifests that exist.
    spk = {}
    for split in all_splits:
        p = out_dir / f"{split}.csv"
        if p.exists():
            spk[split] = {r["speaker"] for r in csv.DictReader(open(p))}
    names = list(spk)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = spk[a] & spk[b]
            assert not overlap, f"speaker overlap {a}/{b}: {sorted(overlap)[:5]}"
    print(f"speaker-disjoint across {names}: OK")


if __name__ == "__main__":
    main()
