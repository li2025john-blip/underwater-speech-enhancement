#!/usr/bin/env python3
"""Reproduce the report's bar chart (fig_wer_bars.pdf) from saved results.

Reads the frozen results (results/results.csv) and the post-freeze results
(results/post_freeze/results.csv), averages multi-seed systems, and draws test WER
at 0 and 10 dB on the three test sets (seen arrays, black, pink). It reads only and
writes a new figure; no results file is modified.

Usage:
    python scripts/plot_report_bars.py [--out results/report_figures/fig_wer_bars.pdf]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Report name -> method names in results.csv (several = seeds, averaged).
SYSTEMS = [
    ("Raw (h0)", ["raw"], "#cfcfcf"),
    ("Delay-and-sum", ["delay_and_sum"], "#9a9a9a"),
    ("DAS + adapter", [f"delay_and_sum+whisper_lora_enc_das_2k{s}" for s in ("", "_s2", "_s3")], "#8fb3d9"),
    ("Aligned Demucs + adapter",
     [f"demucs_m4_aligned+whisper_lora_cascade_m4a_2k{s}" for s in ("", "_s2", "_s3")], "#3d6fb6"),
    ("In-Whisper array", [f"whisper_lora_array_v2_2k{s}" for s in ("", "_s2", "_s3")], "#d9853b"),
]
SPLITS = [("test_seen", "Seen arrays"), ("test_unseen", "Held-out: black"),
          ("test_unseen_pink", "Held-out: pink$^{\\dagger}$")]
SNRS = [0, 10]


def load_results() -> pd.DataFrame:
    frozen = pd.read_csv(ROOT / "results" / "results.csv")
    post = pd.read_csv(ROOT / "results" / "post_freeze" / "results.csv")
    df = pd.concat([frozen, post], ignore_index=True)
    df["snr"] = pd.to_numeric(df["snr_db"], errors="coerce")
    df = df[(df["family"] == "all") & df["split"].isin([s for s, _ in SPLITS])]
    # Post-freeze rows rescored a few frozen cells identically; keep one row per cell.
    return df.drop_duplicates(["method", "split", "snr"], keep="last")


def cell(df: pd.DataFrame, methods, split, snr):
    v = df[df["method"].isin(methods) & (df["split"] == split) & (df["snr"] == snr)]["wer"].to_numpy() * 100
    if len(v) == 0:
        raise ValueError(f"missing results for {methods} / {split} / {snr} dB")
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else np.nan)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "results" / "report_figures" / "fig_wer_bars.pdf"))
    args = ap.parse_args()
    df = load_results()

    plt.rcParams.update({"font.size": 7.5, "font.family": "serif",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 1.85))
    width, x = 0.16, np.arange(len(SPLITS))
    for ax, snr in zip(axs, SNRS):
        for i, (name, methods, color) in enumerate(SYSTEMS):
            stats = [cell(df, methods, split, snr) for split, _ in SPLITS]
            ax.bar(x + (i - 2) * width, [m for m, _ in stats], width, color=color,
                   edgecolor="white", linewidth=0.4, label=name,
                   yerr=[sd for _, sd in stats], error_kw=dict(elinewidth=0.7, capsize=1.2))
        ax.set_xticks(x)
        ax.set_xticklabels([label for _, label in SPLITS])
        ax.text(0.99, 0.97, f"{snr} dB", transform=ax.transAxes, ha="right", va="top",
                fontsize=8, fontweight="bold")
        ax.grid(axis="y", alpha=0.3, lw=0.5)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("WER (%)")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(SYSTEMS), frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 1.02), handlelength=1.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=1.0)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print(f"wrote {out} and {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
