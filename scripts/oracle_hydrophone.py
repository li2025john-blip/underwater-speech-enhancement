"""Best-single-hydrophone oracle (P3a array baseline): for each test example, the hydrophone whose
plain-Whisper transcript has the fewest word errors (ties -> lowest index).

An UPPER BOUND by construction: it selects on the test references. Needs raw, raw_h1, raw_h2, raw_h3
already scored by evaluate.py. Writes outputs/best_single_hydrophone/{split}/: copies of the chosen
files plus their cached transcripts and signal metrics (same audio SHA-1, so evaluate.py reuses them),
and choice.csv.

  python scripts/oracle_hydrophone.py && python scripts/evaluate.py --method best_single_hydrophone
"""
import argparse
import csv
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate as ev  # noqa: E402

METHODS = ["raw", "raw_h1", "raw_h2", "raw_h3"]          # hydrophones 0..3
NAME = "best_single_hydrophone"


def best_hydrophone(per_by_k):
    """{k: [per-example dicts with id, errors]} -> {id: k with fewest errors, lowest k on ties}."""
    errs = {k: {p["id"]: p["errors"] for p in per} for k, per in per_by_k.items()}
    ks = sorted(errs)
    return {i: min(ks, key=lambda k: (errs[k][i], k)) for i in errs[ks[0]]}


def _no_asr(items):
    raise RuntimeError("hydrophone methods must be scored by evaluate.py first (stale transcript)")


def build_oracle(split, cfg, data_root, outputs_root, methods=METHODS):
    outputs_root = Path(outputs_root)
    per = {k: ev.score_examples(m, split, cfg, data_root, outputs_root, _no_asr) for k, m in enumerate(methods)}
    choice = best_hydrophone(per)
    out = outputs_root / NAME / split
    out.mkdir(parents=True, exist_ok=True)
    for name in ("transcripts.csv", "signal_metrics.csv"):
        caches = {k: ev._load_cache(outputs_root / m / split / name) for k, m in enumerate(methods)}
        rows = [caches[k][i] for i, k in sorted(choice.items())]
        ev.write_csv(out / name, rows, list(rows[0]))
    for i, k in choice.items():
        shutil.copyfile(outputs_root / methods[k] / split / f"{i}.flac", out / f"{i}.flac")
    with open(out / "choice.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "hydrophone"])
        w.writerows(sorted(choice.items()))
    return choice


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--splits", nargs="+", default=["test_seen", "test_unseen"])
    ap.add_argument("--config", default=ROOT / "configs" / "data.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    for split in a.splits:
        c = build_oracle(split, cfg, ROOT / cfg["paths"]["processed"], ROOT / cfg["evaluation"]["outputs"])
        counts = {k: list(c.values()).count(k) for k in range(len(METHODS))}
        print(f"{split}: oracle picks per hydrophone {counts}", flush=True)


if __name__ == "__main__":
    main()
