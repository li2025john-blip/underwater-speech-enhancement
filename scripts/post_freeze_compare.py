"""Post-freeze: paired comparisons over test_seen + test_unseen (data/processed) and test_unseen_pink (data/processed_v2)
in ONE compare_A_vs_B.csv, from cached transcripts only (no ASR: a cache miss raises).

Why: `evaluate.py --compare A B` rewrites compare_A_vs_B.csv for the splits of that call, and the two data roots need two
calls, so the second call (pink) replaced the first's rows. Same bootstrap (fixed seed) as evaluate.py, so the numbers
equal the ones the runs printed.

  python scripts/post_freeze_compare.py A B [A B ...]
"""
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate as ev  # noqa: E402

POST = ROOT / "results" / "post_freeze"
SPLITS = [("test_seen", ROOT / "data/processed"), ("test_unseen", ROOT / "data/processed"),
          ("test_unseen_pink", ROOT / "data/processed_v2")]


def _no_asr(items):
    raise RuntimeError("post_freeze_compare uses cached transcripts only; score both methods with evaluate.py first")


def compare(a, b, cfg, outputs=POST / "outputs"):
    rows = []
    for split, data in SPLITS:
        if not ((outputs / a / split).exists() and (outputs / b / split).exists()):
            continue
        pa = ev.score_examples(a, split, cfg, data, outputs, _no_asr)
        pb = ev.score_examples(b, split, cfg, data, outputs, _no_asr)
        rows += ev.compare_methods(a, pa, b, pb, split, cfg)
    path = POST / f"compare_{a}_vs_{b}.csv"
    ev.write_csv(path, rows, ev.COMPARE_FIELDS)
    return path, rows


def main():
    cfg = yaml.safe_load(open(ROOT / "configs" / "data.yaml"))
    args = sys.argv[1:]
    assert args and len(args) % 2 == 0, __doc__
    for a, b in zip(args[::2], args[1::2]):
        path, rows = compare(a, b, cfg)
        for r in rows:
            if r["family"] == "all":
                print(f"{r['split']:17s} snr {r['snr_db']!s:>4}  WER {b} - {a} = {100 * r['wer_diff']:+5.1f} pts "
                      f"[{100 * r['diff_ci_lo']:+5.1f}, {100 * r['diff_ci_hi']:+5.1f}]")
        print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
