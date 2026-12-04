"""Post-freeze analysis (no training): how different are the 4 hydrophones, and how much is there to gain by
selecting one? Per family (test_seen's purple/yellow/blue, black = test_unseen, pink = test_unseen_pink):

1. Mean |correlation| between hydrophone 0 and hydrophones 1-3 on the received speech (`_rx.flac`, which is the
   aligned speech region, 16 kHz), averaged over the 3 pairs and then over utterances. Two versions:
   - `corr_zero_lag`: |Pearson r| of the real waveforms at zero lag;
   - `corr_aligned`: peak |normalized complex cross-correlation| of the analytic signals within +-max_lag_ms, i.e.
     the coherence left after the best integer lag and one carrier phase per utterance (the criterion
     `src.enhance.align_channels` maximizes, same +-10 ms window from `baselines.align.max_lag_ms`).
2. Oracle best-single-hydrophone WER minus delay-and-sum WER (both plain Whisper small.en) at each SNR, from the
   scored `best_single_hydrophone` and `delay_and_sum` rows. The oracle picks per example using the test
   references, so this is an upper bound on what hydrophone *selection* can gain over delay-and-sum.

Writes results/post_freeze/hydrophone_diversity.csv (long) and .md (one small table).
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
SNRS = ("0", "5", "10", "20")
NOTES = ("Post-freeze, exploratory. Correlation: mean over hydrophones 1-3 of |corr(h0, hk)| on each example's received "
         "speech (`_rx.flac`, 16 kHz), then over examples; *aligned* = peak |normalized complex cross-correlation| of the "
         "analytic signals within +-10 ms (best integer lag + one carrier phase per utterance, as in `align_channels`). "
         "Oracle - DAS: corpus WER of the best single hydrophone per example (fewest plain-Whisper errors against the "
         "reference, so an upper bound) minus delay-and-sum WER, plain Whisper small.en, in points; in brackets oracle vs "
         "DAS WER (%). Negative = selecting one whole hydrophone per utterance could beat delay-and-sum. "
         "n per SNR: 200 per test set; test_seen split by family = purple 76, yellow 59, blue 65 (column n_utts in the csv).")
# (label, split, data root, results.csv holding its scored rows, family filter or "all")
GROUPS = [("purple", "test_seen", "data/processed", "results/results.csv", "purple"),
          ("yellow", "test_seen", "data/processed", "results/results.csv", "yellow"),
          ("blue", "test_seen", "data/processed", "results/results.csv", "blue"),
          ("test_seen (3 families)", "test_seen", "data/processed", "results/results.csv", "all"),
          ("black (test_unseen)", "test_unseen", "data/processed", "results/results.csv", "all"),
          ("pink (test_unseen_pink)", "test_unseen_pink", "data/processed_v2", "results/post_freeze/results.csv", "all")]


def pair_correlations(x, fs, max_lag_ms):
    """(T, M) audio -> (zero-lag |r|, lag-and-phase-aligned |r|), each an array over channels 1..M-1 against 0."""
    from scipy.signal import correlate, correlation_lags, hilbert

    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(axis=0)
    a = hilbert(x, axis=0)
    t = x.shape[0]
    lags = correlation_lags(t, t, mode="full")
    ok = np.abs(lags) <= int(round(max_lag_ms * fs / 1000))
    r0, rmax = [], []
    for k in range(1, x.shape[1]):
        r0.append(abs(np.dot(x[:, 0], x[:, k])) / np.sqrt(np.dot(x[:, 0], x[:, 0]) * np.dot(x[:, k], x[:, k])))
        c = correlate(a[:, 0], a[:, k], mode="full", method="fft")[ok]
        rmax.append(np.abs(c).max() / np.sqrt(np.sum(np.abs(a[:, 0]) ** 2) * np.sum(np.abs(a[:, k]) ** 2)))
    return np.array(r0), np.array(rmax)


def _one(args):
    path, fs, max_lag_ms = args
    x, _ = sf.read(path, dtype="float64")
    r0, rmax = pair_correlations(x, fs, max_lag_ms)
    return r0.mean(), rmax.mean()


def correlations(split, data_root, fs, max_lag_ms, workers=2):
    """{(family, snr): [(r0, rmax) per utterance]} for one split."""
    meta = list(csv.DictReader(open(ROOT / data_root / split / "metadata.csv")))
    jobs = [(ROOT / data_root / split / f"{m['id']}_rx.flac", fs, max_lag_ms) for m in meta]
    with ProcessPoolExecutor(workers) as pool:
        vals = list(pool.map(_one, jobs, chunksize=16))
    out = {}
    for m, v in zip(meta, vals):
        snr = str(int(float(m["snr_requested_db"])))
        for fam in (m["family"], "all"):
            out.setdefault((fam, snr), []).append(v)
    return out


def _wer(rows, method, split, family, snr):
    for r in rows:
        if (r["method"], r["split"], r["family"], r["snr_db"]) == (method, split, family, snr):
            return 100 * float(r["wer"])
    return None


def main():
    cfg = yaml.safe_load(open(ROOT / "configs" / "data.yaml"))
    fs, max_lag = cfg["audio"]["fs"], cfg["baselines"]["align"]["max_lag_ms"]
    cache, long_rows = {}, []
    for label, split, data, res, fam in GROUPS:
        if split not in cache:
            print(f"correlations: {split}", file=sys.stderr, flush=True)
            cache[split] = correlations(split, data, fs, max_lag)
        rows = list(csv.DictReader(open(ROOT / res)))
        for snr in SNRS + ("all",):
            v = [x for s in (SNRS if snr == "all" else (snr,)) for x in cache[split][(fam, s)]]
            das = _wer(rows, "delay_and_sum", split, fam, snr) if snr != "all" else None
            ora = _wer(rows, "best_single_hydrophone", split, fam, snr) if snr != "all" else None
            long_rows.append({"group": label, "split": split, "family": fam, "snr_db": snr, "n_utts": len(v),
                              "corr_zero_lag": round(float(np.mean([a for a, _ in v])), 4),
                              "corr_aligned": round(float(np.mean([b for _, b in v])), 4),
                              "wer_das": None if das is None else round(das, 2),
                              "wer_oracle_single": None if ora is None else round(ora, 2),
                              "oracle_minus_das": None if das is None or ora is None else round(ora - das, 2)})
    out = ROOT / "results" / "post_freeze" / "hydrophone_diversity.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(long_rows[0]))
        w.writeheader()
        w.writerows(long_rows)
    by = {(r["group"], r["snr_db"]): r for r in long_rows}
    md = ["| family | corr h0–h1..3, zero lag (all SNR / 20 dB) | corr h0–h1..3, lag+phase aligned (all SNR / 20 dB) | "
          + " | ".join(f"oracle − DAS, {s} dB (pts)" for s in SNRS) + " |",
          "|---|---|---|" + "---|" * len(SNRS)]
    for label, *_ in GROUPS:
        a, t = by[(label, "all")], by[(label, "20")]
        cells = [f"{by[(label, s)]['oracle_minus_das']:+.1f} ({by[(label, s)]['wer_oracle_single']:.1f} vs "
                 f"{by[(label, s)]['wer_das']:.1f})" if by[(label, s)]["oracle_minus_das"] is not None else "–"
                 for s in SNRS]
        md.append(f"| {label} | {a['corr_zero_lag']:.3f} / {t['corr_zero_lag']:.3f} | "
                  f"{a['corr_aligned']:.3f} / {t['corr_aligned']:.3f} | " + " | ".join(cells) + " |")
    md += ["", NOTES]
    (out.with_suffix(".md")).write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
