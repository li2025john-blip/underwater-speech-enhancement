"""Block 1.1: per-split / per-family counts, audio hours and flags -> results/dataset_summary.csv."""
import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from dataset_summary import summarize  # noqa: E402

FS = 16000


def make(tmp, split, examples):
    """examples: (id, utt, family, clean seconds, align_fail)."""
    d = tmp / split
    d.mkdir(parents=True)
    rows = []
    for i, u, fam, sec, fail in examples:
        if not (d / f"{u}_clean.flac").exists():
            sf.write(d / f"{u}_clean.flac", np.zeros(int(sec * FS)), FS, subtype="PCM_16")
        rows.append({"id": i, "utt_id": u, "family": fam, "clean_path": f"{u}_clean.flac",
                     "align_fail": str(fail), "truncated": "False"})
    with open(d / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_summarize_counts_hours_and_flags(tmp_path):
    # Test split: 1 utterance x 2 SNRs (2 examples, 1 utterance); train: 2 utterances.
    make(tmp_path, "test_seen", [("a_snr+0", "a", "blue", 36.0, False), ("a_snr+5", "a", "blue", 36.0, True)])
    make(tmp_path, "train", [("b", "b", "purple", 72.0, False), ("c", "c", "yellow", 18.0, False)])
    rows = summarize(tmp_path, ["train", "val", "test_seen"])
    key = {(r["split"], r["family"]): r for r in rows}
    t = key[("test_seen", "blue")]
    assert (t["n_utts"], t["n_examples"], t["n_flagged"]) == (1, 2, 1)
    assert t["hours"] == 0.02 and t["utt_hours"] == 0.01        # examples count each SNR once
    assert key[("test_seen", "all")]["n_examples"] == 2
    tr = key[("train", "all")]
    assert (tr["n_utts"], tr["n_examples"], tr["hours"]) == (2, 2, 0.025)
    assert key[("train", "purple")]["hours"] == 0.02
    assert ("val", "all") not in key                           # split not generated yet: skipped
    assert key[("total", "all")]["n_examples"] == 4 and key[("total", "all")]["n_flagged"] == 1
