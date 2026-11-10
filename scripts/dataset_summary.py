"""Block 1.1: dataset status -> results/dataset_summary.csv.

Per split x family (plus family = all, and a total row): utterances, examples, audio hours of the
examples (a test utterance counts once per grid SNR) and of the unique utterances, and the number of
examples flagged as alignment failures or truncated. Durations come from the clean targets.

  python scripts/dataset_summary.py
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ["train", "val", "test_seen", "test_unseen"]
FIELDS = ["split", "family", "n_utts", "n_examples", "hours", "utt_hours", "n_flagged", "n_truncated"]


def _row(split, family, ex, dur):
    utts = {e["utt_id"] for e in ex}
    return {"split": split, "family": family, "n_utts": len(utts), "n_examples": len(ex),
            "hours": round(sum(dur[e["utt_id"]] for e in ex) / 3600, 3),
            "utt_hours": round(sum(dur[u] for u in utts) / 3600, 3),
            "n_flagged": sum(e["align_fail"] == "True" for e in ex),
            "n_truncated": sum(e["truncated"] == "True" for e in ex)}


def summarize(data_root, splits):
    rows, every, dur = [], [], {}
    for split in splits:
        path = Path(data_root) / split / "metadata.csv"
        if not path.exists():
            print(f"{split}: no metadata.csv yet, skipped", file=sys.stderr)
            continue
        with open(path, newline="") as f:
            ex = list(csv.DictReader(f))
        for e in ex:
            if e["utt_id"] not in dur:
                info = sf.info(Path(data_root) / split / e["clean_path"])
                dur[e["utt_id"]] = info.frames / info.samplerate
        fams = defaultdict(list)
        for e in ex:
            fams[e["family"]].append(e)
        rows += [_row(split, fam, fams[fam], dur) for fam in sorted(fams)]
        rows.append(_row(split, "all", ex, dur))
        every += ex
    if every:
        rows.append(_row("total", "all", every, dur))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=ROOT / "configs" / "data.yaml")
    ap.add_argument("--data", default=None, help="dataset root (default: paths.processed)")
    ap.add_argument("--out", default=None, help="CSV (default: results/dataset_summary.csv)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    rows = summarize(Path(a.data or ROOT / cfg["paths"]["processed"]), SPLITS)
    out = Path(a.out or ROOT / cfg["paths"]["results"] / "dataset_summary.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['split']:12s} {r['family']:7s} utts {r['n_utts']:5d}  examples {r['n_examples']:5d}  "
              f"{r['hours']:6.2f} h ({r['utt_hours']:5.2f} h unique)  flagged {r['n_flagged']}  truncated {r['n_truncated']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
