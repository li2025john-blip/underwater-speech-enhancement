"""P0 check: a regenerated split (with chirps) must reproduce the original split exactly.

  python scripts/runs/verify_regenerated.py --split test_seen [--old data/processed] [--new data/processed_v2]
                                       [--subset]

For every example of the old split (read-only):
  - the new metadata.csv has the same ids in the same order, and every original column is equal
    (except elapsed_s, which is wall-clock time);
  - {id}_rx.flac, {id}_gap.flac and {utt}_clean.flac are byte-identical (SHA-256); if the bytes
    differ, decoded samples are compared too so the report says whether the audio differs;
  - {id}_chirp.flac exists: PCM_16, audio.fs, (n_chirp + gap_guard) x M; chirp_clipped counted.
--subset: the new split may hold only the first N examples of the old one (smoke tests).
--allow-extra: the new split may hold more examples after the old ones (P0+ batches); those must
  have their rx/gap/clean files and a valid chirp.
Exits 1 on any mismatch (and prints every one), 0 otherwise.
"""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_meta(path):
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        return r.fieldnames, list(r)


def verify(old_dir, new_dir, cfg, subset=False, allow_extra=False):
    """Returns (problems: list[str], stats: dict)."""
    problems = []
    old_fields, old = read_meta(old_dir / "metadata.csv")
    new_fields, new = read_meta(new_dir / "metadata.csv")
    if new_fields[: len(old_fields)] != old_fields:
        problems.append(f"new metadata columns do not start with the old ones: {new_fields}")
    n = len(new) if subset else len(old)
    if (subset and len(new) > len(old)) or (allow_extra and len(new) < len(old)) \
            or (not subset and not allow_extra and len(new) != len(old)):
        problems.append(f"example count: old {len(old)}, new {len(new)}")
    n = min(n, len(new), len(old))
    fs = cfg["audio"]["fs"]
    n_chirp = round(cfg["chirp"]["duration_s"] * fs) + round(cfg["alignment"]["gap_guard_s"] * fs)
    M = cfg["channels"]["M"]
    stats = {"examples": n, "files_identical": 0, "chirps": 0, "chirp_clipped": 0, "clean_checked": 0,
             "extra": 0}
    seen_clean, old_ids = set(), {m["id"] for m in old}
    pairs = list(zip(old[:n], new[:n])) + ([(None, m) for m in new[n:]] if allow_extra else [])
    for mo, mn in pairs:
        if mo is None:                  # extra example: no original to compare, only completeness
            stats["extra"] += 1
            for name in (mn["rx_path"], mn["gap_path"], mn["clean_path"]):
                if not (new_dir / name).is_file():
                    problems.append(f"{mn['id']}: {name} missing in new split")
            if mn["id"] in old_ids:
                problems.append(f"{mn['id']}: extra row repeats an original id")
        eid = mn["id"]
        diff = [] if mo is None else [k for k in old_fields if k != "elapsed_s" and mo[k] != mn.get(k)]
        if diff:
            problems.append(f"{eid}: metadata differs in {diff}: "
                            + "; ".join(f"{k} {mo[k]!r} -> {mn.get(k)!r}" for k in diff[:5]))
            continue
        files = [] if mo is None else [mo["rx_path"], mo["gap_path"]]
        if mo is not None and mo["clean_path"] not in seen_clean:
            files.append(mo["clean_path"])
            seen_clean.add(mo["clean_path"])
            stats["clean_checked"] += 1
        for name in files:
            po, pn = old_dir / name, new_dir / name
            if not pn.exists():
                problems.append(f"{eid}: {name} missing in new split")
                continue
            if sha256(po) == sha256(pn):
                stats["files_identical"] += 1
                continue
            a, fa = sf.read(po, dtype="int16")
            b, fb = sf.read(pn, dtype="int16")
            same_audio = fa == fb and a.shape == b.shape and np.array_equal(a, b)
            problems.append(f"{eid}: {name} bytes differ (decoded samples "
                            f"{'identical' if same_audio else 'DIFFER'})")
        pc = new_dir / mn.get("chirp_path", "")
        if not mn.get("chirp_path") or not pc.is_file():
            problems.append(f"{eid}: chirp file missing")
            continue
        info = sf.info(pc)
        if info.subtype != cfg["audio"]["subtype"] or info.samplerate != fs \
                or info.frames != n_chirp or info.channels != M:
            problems.append(f"{eid}: chirp {info.subtype} {info.samplerate} Hz {info.frames}x{info.channels}, "
                            f"expected {cfg['audio']['subtype']} {fs} Hz {n_chirp}x{M}")
            continue
        stats["chirps"] += 1
        stats["chirp_clipped"] += mn["chirp_clipped"] == "True"
    return problems, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--split", required=True)
    ap.add_argument("--old", default=ROOT / "data/processed")
    ap.add_argument("--new", default=ROOT / "data/processed_v2")
    ap.add_argument("--config", default=ROOT / "configs/data.yaml")
    ap.add_argument("--subset", action="store_true")
    ap.add_argument("--allow-extra", action="store_true")
    ap.add_argument("--max-chirp-clip-frac", type=float, default=None,
                    help="fail if more than this fraction of examples have chirp_clipped set")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    problems, stats = verify(Path(args.old) / args.split, Path(args.new) / args.split, cfg, args.subset, args.allow_extra)
    if args.max_chirp_clip_frac is not None and stats["chirps"] \
            and stats["chirp_clipped"] > args.max_chirp_clip_frac * stats["chirps"]:
        problems.append(f"chirp_clipped {stats['chirp_clipped']} / {stats['chirps']} exceeds "
                        f"{args.max_chirp_clip_frac:.1%}: propose a separate chirp gain")
    for p in problems:
        print("MISMATCH", p)
    print(f"{args.split}: {stats} problems {len(problems)}")
    print("VERIFY PASS" if not problems else "VERIFY FAIL")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
