"""P0+: more training utterances, appended to manifests/train.csv in batches.

  python scripts/extend_train_manifest.py --plan             # write manifests/train_extra.csv
  python scripts/extend_train_manifest.py --append-batch 1   # append batch 1 to manifests/train.csv

Pool: train-clean-100 utterances within utterances.{min,max}_duration_s that are not already in
manifests/train.csv as of planning time (the original 2000). The pool is shuffled once with
np.random.default_rng([seed, extra_train.stream]) and cut into batches of extra_train.batch_size
(last batch smaller if the pool runs out; at most extra_train.target utterances); each batch is
sorted by id. train_extra.csv records id, path, transcript, speaker, duration, batch.

Appending only adds rows (existing rows are left byte-for-byte as they are); make_dataset.py then
resumes the train split and generates only the new ids. Per-example seeds hash
(seed, split, utterance_id), so new utterances get new seeds and existing examples are unchanged.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_manifest import FIELDS, read_subset  # noqa: E402


def plan_batches(pool, used, seed, stream, batch_size, target, exclude=()):
    """pool: rows in duration bounds (sorted by id). Returns rows not in `used` with a 'batch' key.

    `exclude` ids are dropped AFTER the shuffle and batching, so excluding one never moves any
    other utterance to a different batch (its batch is just one smaller)."""
    unused = [r for r in pool if r["id"] not in used]
    order = np.random.default_rng([seed, stream]).permutation(len(unused))[:target]
    out = []
    for b, start in enumerate(range(0, len(order), batch_size), start=1):
        rows = sorted((unused[i] for i in order[start:start + batch_size]), key=lambda r: r["id"])
        out += [{**r, "batch": b} for r in rows if r["id"] not in set(exclude)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true")
    g.add_argument("--append-batch", type=int)
    ap.add_argument("--config", default=ROOT / "configs/data.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    ex = cfg["extra_train"]
    man = ROOT / cfg["paths"]["manifests"]
    train_csv, extra_csv = man / "train.csv", man / "train_extra.csv"
    with open(train_csv, newline="") as f:
        train = list(csv.DictReader(f))

    if args.plan:
        if extra_csv.exists():
            sys.exit(f"{extra_csv} exists; not overwriting")
        lo, hi = cfg["utterances"]["min_duration_s"], cfg["utterances"]["max_duration_s"]
        rows = read_subset(ROOT / cfg["paths"]["librispeech"] / cfg["splits"]["train"]["subset"])
        pool = [r for r in rows if lo <= r["duration"] <= hi]
        extra = plan_batches(pool, {r["id"] for r in train}, cfg["seed"], ex["stream"],
                             ex["batch_size"], ex["target"], ex.get("exclude_ids", ()))
        with open(extra_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS + ["batch"])
            w.writeheader()
            for r in extra:
                w.writerow({**r, "duration": f"{r['duration']:.4f}"})
        n_unused = len([r for r in pool if r["id"] not in {t["id"] for t in train}])
        sizes = np.bincount([r["batch"] for r in extra])[1:]
        print(f"pool {len(pool)} in [{lo:g},{hi:g}] s; {n_unused} unused; planned {len(extra)} "
              f"in batches {sizes.tolist()}")
        return

    with open(extra_csv, newline="") as f:
        batch = [r for r in csv.DictReader(f) if int(r["batch"]) == args.append_batch]
    if not batch:
        sys.exit(f"no batch {args.append_batch} in {extra_csv}")
    have = {r["id"] for r in train}
    present = [r["id"] in have for r in batch]
    if all(present):
        print(f"batch {args.append_batch} already in {train_csv}; nothing to do")
        return
    if any(present):
        sys.exit(f"batch {args.append_batch} partly in {train_csv}; inspect it")
    raw = train_csv.read_bytes()
    if not raw.endswith(b"\n"):
        sys.exit(f"{train_csv} does not end with a newline; inspect it")
    with open(train_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writerows(batch)
    print(f"appended batch {args.append_batch}: {len(batch)} rows -> {len(train) + len(batch)} in {train_csv}")


if __name__ == "__main__":
    main()
