"""Post-freeze QA for an extra test split (e.g. test_unseen_pink): SNR accuracy, alignment, clipping.
Reads {data}/{split}/metadata.csv and the FLACs; writes only results/post_freeze/qa_{split}.json (no frozen file).

    python scripts/runs/qa_extra_split.py --data data/processed_v2 --split test_unseen_pink
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[2]


def qa(data, split, cfg):
    d = Path(data) / split
    meta = list(csv.DictReader(open(d / "metadata.csv", newline="")))
    req = np.array([float(m["snr_requested_db"]) for m in meta])
    mea = np.array([float(m["snr_measured_db"]) for m in meta])
    err = mea - req
    peak = np.array([float(m["corr_peak"]) for m in meta])
    lag = np.array([int(m["align_lag"]) for m in meta])
    fail = np.array([m["align_fail"] == "True" for m in meta])
    trunc = np.array([m["truncated"] == "True" for m in meta])
    resid = np.array([int(m["align_residual_samples"]) for m in meta])
    gain = np.array([float(m["rx_gain"]) for m in meta])
    fpk = {"rx": [], "gap": [], "chirp": [], "clean": []}
    full_scale = {"rx": 0, "gap": 0, "chirp": 0, "clean": 0}
    lens_ok = 0
    for m in meta:
        for k, col in (("rx", "rx_path"), ("gap", "gap_path"), ("chirp", "chirp_path"), ("clean", "clean_path")):
            x = sf.read(d / m[col], dtype="int16")[0]
            fpk[k].append(int(np.abs(x.astype(np.int32)).max()))
            full_scale[k] += int(np.sum(np.abs(x.astype(np.int32)) >= 32767))
        n_rx = sf.info(d / m["rx_path"]).frames
        info = sf.info(d / m["rx_path"])
        lens_ok += int(n_rx == sf.info(d / m["clean_path"]).frames and info.channels == len(cfg["channels"]["hydrophones"]))
    by_snr = {}
    for s in sorted(set(req)):
        k = req == s
        by_snr[f"{s:g}"] = {"n": int(k.sum()), "snr_err_max_abs_db": float(np.abs(err[k]).max()),
                            "corr_peak_median": float(np.median(peak[k])), "corr_peak_min": float(peak[k].min()),
                            "align_fail": int(fail[k].sum())}
    utts = sorted({m["utt_id"] for m in meta})
    return {"split": split, "n_examples": len(meta), "n_utterances": len(utts),
            "channels": sorted({m["channel"] for m in meta}), "noise_files": {n: sum(m["noise_file"] == n for m in meta)
                                                                          for n in sorted({m["noise_file"] for m in meta})},
            "hydrophones": sorted({m["hydrophones"] for m in meta}),
            "snr": {"max_abs_error_db": float(np.abs(err).max()), "mean_error_db": float(err.mean())},
            "alignment": {"fail": int(fail.sum()), "fail_rate": float(fail.mean()), "truncated": int(trunc.sum()),
                          "corr_peak": {"min": float(peak.min()), "p05": float(np.percentile(peak, 5)),
                                        "median": float(np.median(peak)), "max": float(peak.max())},
                          "lag_samples": {"min": int(lag.min()), "median": float(np.median(lag)), "max": int(lag.max())},
                          "residual_samples": {"min": int(resid.min()), "max": int(resid.max()),
                                               "abs_le_2": int((np.abs(resid) <= 2).sum())},
                          "threshold": cfg["alignment"]["min_corr_peak"]},
            "clipping": {"rx_gain_below_1": int((gain < 1).sum()), "rx_gain_min": float(gain.min()),
                         "chirp_clipped_flag": int(sum(m["chirp_clipped"] == "True" for m in meta)),
                         "full_scale_samples": full_scale,
                         "max_abs_int16": {k: int(max(v)) for k, v in fpk.items()}},
            "files_consistent": f"{lens_ok}/{len(meta)} rx length == clean length and M channels",
            "gap_chirp_echo_contaminated": sorted({m.get("gap_chirp_echo_contaminated", "") for m in meta}),
            "by_snr": by_snr}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs" / "data.yaml"))
    r = qa(ROOT / a.data, a.split, cfg)
    out = Path(a.out) if a.out else ROOT / "results" / "post_freeze" / f"qa_{a.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(r, open(out, "w"), indent=2)
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
