"""results/wer_vs_snr_report.png: the report's headline figure (overnight item 3c).

Six systems, families combined, one panel per test split. Each system is drawn at its original seed
(seed 230) with its 95% bootstrap CI as an error bar; seed repeats (`_s2`, `_s3`), where they exist,
are drawn as small hollow markers at the same x. Systems are x-offset so the bars do not overlap.
The "best learned front end" is chosen by **val** WER among the learned array front ends and fusion
models (never by test WER).

Colours: the reference categorical palette, slots 1-6 in fixed order (validated as an ordered set);
each system also has its own marker shape, so identity is not carried by colour alone.
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIXED = ["raw", "delay_and_sum", "demucs_m4_aligned", "delay_and_sum+whisper_lora_enc_das_2k",
         "demucs_m4_aligned+whisper_lora_cascade_m4a_2k"]
FRONT_ENDS = ["whisper_lora_array_2k", "whisper_lora_array_das_2k", "whisper_lora_array_dasanchor_2k",
              "whisper_lora_array_v2_2k", "whisper_lora_cbf_2k", "whisper_lora_fusion_2k", "whisper_lora_fusion_v2_2k"]
LABELS = {"raw": "raw h0 → Whisper", "delay_and_sum": "delay-and-sum → Whisper",
          "demucs_m4_aligned": "Demucs M=4 (aligned) → Whisper",
          "delay_and_sum+whisper_lora_enc_das_2k": "delay-and-sum → LoRA (enc, trained on DAS)",
          "demucs_m4_aligned+whisper_lora_cascade_m4a_2k": "Demucs M=4 (aligned) → LoRA (enc+dec, trained on it)"}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e8e7e3"
SPLITS = [("test_seen", "test_seen (training families, last 30% of each run)"),
          ("test_unseen", "test_unseen (held-out family)")]
SEEDS = ("_s2", "_s3")


def _wer(rows, m, sp):
    return {float(r["snr_db"]): r for r in rows
            if r["method"] == m and r["split"] == sp and r["family"] == "all" and r["snr_db"] != "all"}


def best_front_end(rows):
    val = {r["method"]: float(r["wer"]) for r in rows if r["method"] in FRONT_ENDS and r["split"] == "val"
           and r["family"] == "all" and r["snr_db"] == "all"}
    return min(val, key=val.get) if val else None


def _seed_name(m, s):
    return m + s


def plot(rows, out):
    fe = best_front_end(rows)
    systems = FIXED + ([fe] if fe else [])
    labels = {**LABELS, **({fe: f"best learned front end: {fe.replace('whisper_lora_', '')} (by val WER)"} if fe else {})}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    width = 0.55
    top = 0.0
    for ax, (sp, title) in zip(axes, SPLITS):
        for k, m in enumerate(systems):
            d = _wer(rows, m, sp)
            if not d:
                continue
            snrs = sorted(d)
            off = (k - (len(systems) - 1) / 2) * width
            x = [s + off for s in snrs]
            y = [100 * float(d[s]["wer"]) for s in snrs]
            lo = [y_ - 100 * float(d[s]["wer_ci_lo"]) for s, y_ in zip(snrs, y)]
            hi = [100 * float(d[s]["wer_ci_hi"]) - y_ for s, y_ in zip(snrs, y)]
            top = max(top, max(y_ + h for y_, h in zip(y, hi)))
            ax.plot(x, y, color=COLORS[k], lw=1.2, alpha=0.5, zorder=2)
            ax.errorbar(x, y, yerr=[lo, hi], fmt=MARKERS[k], ms=6.5, color=COLORS[k], ecolor=COLORS[k],
                        elinewidth=1.4, capsize=2.5, mec="white", mew=0.8, zorder=3,
                        label=labels.get(m, m) if ax is axes[0] else None)
            for s in SEEDS:
                ds = _wer(rows, _seed_name(m, s), sp)
                if ds:
                    ax.plot([v + off for v in sorted(ds)], [100 * float(ds[v]["wer"]) for v in sorted(ds)],
                            MARKERS[k], ms=4, mfc="none", mec=COLORS[k], mew=1.0, zorder=4)
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
        ax.set_xticks([0, 5, 10, 20])
        ax.set_xlabel("SNR (dB, in-band)", color=INK2)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(INK2)
        ax.tick_params(colors=INK2)
    axes[0].set_ylim(0, top * 1.04)
    axes[0].set_ylabel("WER (%), Whisper small.en", color=INK2)
    fig.legend(loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.01, 0.995, "Points: seed 230 with 95% bootstrap CI (utterances); hollow markers: seed repeats.",
             fontsize=8.5, color=INK2, va="top")
    fig.tight_layout(rect=(0, 0.2, 1, 0.97))
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    return fe


def main():
    rows = list(csv.DictReader(open(ROOT / "results" / "results.csv")))
    fe = plot(rows, ROOT / "results" / "wer_vs_snr_report.png")
    print(f"best learned front end (val WER): {fe}", file=sys.stderr)


if __name__ == "__main__":
    main()
