"""Reference conditions for the results table, written as method folders for scripts/evaluate.py.

  channel_only   noise-free replay through the channel (hydrophone 0), same shift-down and crop as
                 the test examples. Recovered exactly (up to PCM_16 rounding) from two saved SNRs of
                 the same utterance, which share the channel draw and the noise realization:
                 rx_s = g_s (y + alpha_s w)  ->  y (src.preprocess.noise_free_from_pair). Uses the
                 highest-SNR pair whose align_lag (crop) agrees. One file per example id, identical
                 across the utterance's SNRs (evaluate.py transcribes each unique file once).
  clean_target   the clean target itself (Whisper's floor on band-limited speech).

  python scripts/reference_conditions.py
"""
import argparse
import csv
import itertools
import os
import sys
from collections import defaultdict
from pathlib import Path

import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocess import noise_free_from_pair  # noqa: E402


def choose_pair(examples):
    """Highest-SNR pair of examples with the same align_lag (same crop of the received stream)."""
    by_snr = sorted(examples, key=lambda m: -float(m["snr_requested_db"]))
    for a, b in itertools.combinations(by_snr, 2):
        if a["align_lag"] == b["align_lag"]:
            return a, b
    raise ValueError(f"{examples[0]['utt_id']}: no two SNRs share an align_lag")


def _write(path, x, cfg):
    tmp = path.with_name(path.name + ".partial")
    sf.write(tmp, x, cfg["audio"]["fs"], subtype=cfg["audio"]["subtype"], format="FLAC")
    os.replace(tmp, path)


def run(split, cfg, data_root, outputs_root):
    h = cfg["baselines"]["hydrophone"]
    src = Path(data_root) / split
    with open(src / "metadata.csv", newline="") as f:
        meta = list(csv.DictReader(f))
    groups = defaultdict(list)
    for m in meta:
        groups[m["utt_id"]].append(m)
    out_ch = Path(outputs_root) / "channel_only" / split
    out_cl = Path(outputs_root) / "clean_target" / split
    out_ch.mkdir(parents=True, exist_ok=True)
    out_cl.mkdir(parents=True, exist_ok=True)
    pairs = []
    for utt, ex in groups.items():
        a, b = choose_pair(ex)
        ra, rb = sf.read(src / a["rx_path"])[0][:, h], sf.read(src / b["rx_path"])[0][:, h]
        y = noise_free_from_pair(ra, float(a["noise_alpha"]), float(a["rx_gain"]),
                                 rb, float(b["noise_alpha"]), float(b["rx_gain"]))
        clean = sf.read(src / ex[0]["clean_path"])[0]
        for m in ex:
            _write(out_ch / f"{m['id']}.flac", y, cfg)
            _write(out_cl / f"{m['id']}.flac", clean, cfg)
        pairs.append({"utt_id": utt, "snr_a": a["snr_requested_db"], "snr_b": b["snr_requested_db"],
                      "align_lag": a["align_lag"]})
    with open(out_ch / "pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0]))
        w.writeheader()
        w.writerows(pairs)
    return len(groups)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--splits", nargs="+", default=["test_seen", "test_unseen"])
    ap.add_argument("--config", default=ROOT / "configs" / "data.yaml")
    ap.add_argument("--data", default=None)
    ap.add_argument("--outputs", default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    data = Path(a.data or ROOT / cfg["paths"]["processed"])
    outputs = Path(a.outputs or ROOT / cfg["evaluation"]["outputs"])
    for split in a.splits:
        print(f"{split}: {run(split, cfg, data, outputs)} utterances -> channel_only, clean_target", flush=True)


if __name__ == "__main__":
    main()
