"""Step 10 QA checks. Run one check per subcommand; outputs go to results/.

  python scripts/check_dataset.py ssb-band   # Step 5: shifted tx lies inside each channel's band
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.channel import load_channel_table  # noqa: E402
from src.preprocess import assemble_tx, clean_target, ensure_chirp_file  # noqa: E402
from src.ssb import out_of_band_db, shift_up_for_channel  # noqa: E402

INK, INK2, SERIES1, BAND = "#0b0b0b", "#52514e", "#2a78d6", "#e8e7e3"


def channels_in_use(cfg, table):
    """One representative run per family in use (rows within a family share fc/band)."""
    fams = cfg["channels"]["train_families"] + cfg["channels"]["held_out_families"]
    out = {}
    for fam in fams:
        runs = cfg["channels"]["runs"][fam]
        for r in runs:
            out[r] = table[r]
    return out


def check_ssb_band(cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = load_channel_table(ROOT / cfg["channels"]["noise_table"])
    chans = channels_in_use(cfg, table)
    chirp = ensure_chirp_file(ROOT / cfg["chirp"]["file"], cfg)
    rows = list(csv.DictReader(open(ROOT / cfg["paths"]["manifests"] / "val.csv")))
    rows = rows[: cfg["qa"]["n_band_check"]]
    txs = [assemble_tx(clean_target(ROOT / r["path"], cfg), chirp, cfg)[0] for r in rows]

    fs_pb = cfg["ssb"]["fs_passband_hz"]
    results, example = [], {}
    for name, ch in chans.items():
        oobs = []
        for i, tx in enumerate(txs):
            x, f_shift = shift_up_for_channel(tx, cfg, ch)  # raises if out of band / Nyquist
            oobs.append(out_of_band_db(x, fs_pb, ch["band_lo_hz"], ch["band_hi_hz"]))
            if i == 0 and ch["family"] not in example:
                example[ch["family"]] = (name, ch, x, f_shift)
        results.append({"channel": name, "family": ch["family"], "fc_hz": ch["fc_hz"],
                        "f_shift_hz": f_shift, "band_lo_hz": ch["band_lo_hz"],
                        "band_hi_hz": ch["band_hi_hz"], "speech_lo_hz": f_shift + 300,
                        "speech_hi_hz": f_shift + 3400, "n_utts": len(txs),
                        "worst_out_of_band_db": max(oobs), "median_out_of_band_db": np.median(oobs)})

    out_dir = ROOT / cfg["paths"]["results"]
    with open(out_dir / "ssb_band_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        for r in results:
            w.writerow({k: (f"{v:.2f}" if isinstance(v, float) else v) for k, v in r.items()})
    for r in results:
        print(f"{r['channel']:10s} fc={r['fc_hz']:7.0f}  f_shift={r['f_shift_hz']:7.0f}  "
              f"speech {r['speech_lo_hz']:7.0f}-{r['speech_hi_hz']:7.0f} in band "
              f"{r['band_lo_hz']:7.0f}-{r['band_hi_hz']:7.0f}  out-of-band worst "
              f"{r['worst_out_of_band_db']:6.1f} dB, median {r['median_out_of_band_db']:6.1f} dB")

    # Figure: one panel per family, PSD of the first val utterance's shifted tx.
    fams = list(example)
    fig, axes = plt.subplots(len(fams), 1, figsize=(7, 1.9 * len(fams)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, fam in zip(axes, fams):
        name, ch, x, f_shift = example[fam]
        n = 1 << 16
        seg = x[: len(x) // n * n].reshape(-1, n) if len(x) >= n else x[None, :]
        p = np.mean(np.abs(np.fft.rfft(seg * np.hanning(seg.shape[1]), axis=1)) ** 2, axis=0)
        f = np.fft.rfftfreq(seg.shape[1], 1 / fs_pb) / 1e3
        db = 10 * np.log10(p / p.max() + 1e-30)
        ax.axvspan(ch["band_lo_hz"] / 1e3, min(ch["band_hi_hz"], fs_pb / 2) / 1e3, color=BAND, lw=0)
        ax.plot(f, db, color=SERIES1, lw=1)
        ax.set_ylim(-100, 5)
        ax.set_title(f"{fam} ({name}): fc {ch['fc_hz']/1e3:.2f} kHz, f_shift {f_shift/1e3:.2f} kHz; "
                     f"shaded = valid band", fontsize=9, color=INK, loc="left")
        ax.set_ylabel("PSD (dB)", fontsize=8, color=INK2)
        ax.tick_params(labelsize=8, colors=INK2)
        ax.grid(axis="y", color=BAND, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[-1].set_xlabel("Frequency (kHz)", fontsize=8, color=INK2)
    axes[-1].set_xlim(0, fs_pb / 2e3)
    fig.tight_layout()
    fig.savefig(out_dir / "ssb_band_check.png", dpi=150)
    print(f"wrote {out_dir / 'ssb_band_check.csv'} and {out_dir / 'ssb_band_check.png'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("check", choices=["ssb-band"])
    ap.add_argument("--config", default=ROOT / "configs/data.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    {"ssb-band": check_ssb_band}[args.check](cfg)


if __name__ == "__main__":
    main()
