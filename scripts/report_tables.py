"""Final report tables from results/results.csv (families combined, test splits only).

A method's seed repeats (name with `_s2`, `_s3`, ... anywhere before a control suffix, e.g.
`whisper_lora_array_2k_s2_h0copy`) are pooled with the original: `wer` is the mean over seeds,
`seed_sd` / `seed_min` / `seed_max` the spread, and the 95% CI columns stay those of the original
seed (the one used in the paired bootstraps). WER values are in percent.

    python scripts/report_tables.py            # writes results/final_table.csv and .md
"""
import csv
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("test_seen", "test_unseen")
FIELDS = ["method", "split", "snr_db", "n_seeds", "wer", "wer_ci_lo", "wer_ci_hi",
          "seed_sd", "seed_min", "seed_max", "seeds"]
_SEED = re.compile(r"_s(\d)(?=$|_)")


def base_name(method):
    """'x_s2' -> ('x', 2); 'x_s2_h0copy' -> ('x_h0copy', 2); no suffix -> (method, 1)."""
    m = _SEED.search(method)
    return (method, 1) if not m else (method[:m.start()] + method[m.end():], int(m.group(1)))


def final_rows(results):
    groups = {}
    for r in results:
        if r["family"] != "all" or r["split"] not in SPLITS:
            continue
        b, seed = base_name(r["method"])
        groups.setdefault((b, r["split"], r["snr_db"]), {})[seed] = r
    out = []
    for (b, sp, snr), by_seed in groups.items():
        seeds = [100 * float(by_seed[k]["wer"]) for k in sorted(by_seed)]
        ref = by_seed.get(1, by_seed[min(by_seed)])
        multi = len(seeds) > 1
        out.append({"method": b, "split": sp, "snr_db": snr, "n_seeds": len(seeds),
                    "wer": statistics.mean(seeds),
                    "wer_ci_lo": 100 * float(ref["wer_ci_lo"]), "wer_ci_hi": 100 * float(ref["wer_ci_hi"]),
                    "seed_sd": statistics.stdev(seeds) if multi else "",
                    "seed_min": min(seeds) if multi else "", "seed_max": max(seeds) if multi else "",
                    "seeds": "/".join(f"{s:.1f}" for s in seeds) if multi else ""})
    out.sort(key=lambda r: (r["split"], r["method"], float(r["snr_db"])))
    return out


def cell(r):
    if r["n_seeds"] > 1:
        return f"{r['wer']:.1f} ± {r['seed_sd']:.1f} (n={r['n_seeds']})"
    return f"{r['wer']:.1f} [{r['wer_ci_lo']:.1f}, {r['wer_ci_hi']:.1f}]"


def to_markdown(rows):
    lines = []
    for sp in SPLITS:
        rs = [r for r in rows if r["split"] == sp]
        if not rs:
            continue
        snrs = sorted({r["snr_db"] for r in rs}, key=float)
        by = {}
        for r in rs:
            by.setdefault(r["method"], {})[r["snr_db"]] = r
        order = sorted(by, key=lambda m: by[m].get(snrs[0], {"wer": 1e9})["wer"], reverse=True)
        lines += [f"\n### {sp} (WER %, families combined)\n",
                  "| method | " + " | ".join(f"{s} dB" for s in snrs) + " |",
                  "|---" * (len(snrs) + 1) + "|"]
        lines += [f"| {m} | " + " | ".join(cell(by[m][s]) if s in by[m] else "" for s in snrs) + " |" for m in order]
    return "\n".join(lines) + "\n"


# (stage, method, what it is) in the order the report builds up; methods not in results.csv are skipped
ABLATION = [
    ("1 raw", "raw", "hydrophone 0, plain small.en"),
    ("2 array baselines", "delay_and_sum", "lag + per-250 ms carrier-phase alignment, mean of 4"),
    ("2 array baselines", "best_single_hydrophone", "oracle: per example, the hydrophone with fewest errors"),
    ("3 learned enhancers (h0)", "demucs_ft_wer", "dns64 fine-tuned, STFT loss (milestone)"),
    ("3 learned enhancers (h0)", "demucs_asr", "+ ASR-aware loss (P1a)"),
    ("3 learned enhancers (h0)", "demucs_film_noise", "+ noise-gap FiLM (P1b)"),
    ("3 learned enhancers (array)", "demucs_m4", "dns64, 4 hydrophones in (P3a)"),
    ("3 learned enhancers (array)", "demucs_m4_aligned", "same model, channels aligned onto h0 first"),
    ("4 recognizer adaptation", "whisper_lora_2k", "enc+dec LoRA on raw h0, 2000 utts"),
    ("4 recognizer adaptation", "whisper_lora_enc_2k", "encoder-only LoRA on raw h0, 2000 utts"),
    ("4 recognizer adaptation", "whisper_lora", "enc+dec LoRA on raw h0, 7133 utts"),
    ("5 cascades", "delay_and_sum+whisper_lora_2k", "DAS -> raw-trained enc+dec LoRA"),
    ("5 cascades", "delay_and_sum+whisper_lora_enc_2k", "DAS -> raw-trained encoder LoRA"),
    ("5 cascades", "delay_and_sum+whisper_lora_enc_das_2k", "DAS -> encoder LoRA trained on DAS (matched)"),
    ("5 cascades", "delay_and_sum+whisper_lora_das_2k", "DAS -> enc+dec LoRA trained on DAS (matched)"),
    ("5 cascades", "delay_and_sum+whisper_lora_enc_das_v2", "DAS -> encoder LoRA trained on DAS, 7138 utts"),
    ("5 cascades", "demucs_m4_aligned+whisper_lora_2k", "m4_aligned -> raw-trained enc+dec LoRA"),
    ("5 cascades", "demucs_m4_aligned+whisper_lora_cascade_m4a_2k", "m4_aligned -> enc+dec LoRA trained on it (matched)"),
    ("6 learned array front ends", "whisper_lora_array_2k", "attention over 4 log-mels, residual on h0 + encoder LoRA"),
    ("6 learned array front ends", "whisper_lora_array_das_2k", "+ DAS as 5th token, residual on h0"),
    ("6 learned array front ends", "whisper_lora_array_dasanchor_2k", "+ DAS as 5th token, residual on DAS"),
    ("6 learned array front ends", "whisper_lora_array_v2_2k", "dasanchor + shared norm, context, gated selection"),
    ("6 learned array front ends", "whisper_lora_cbf_2k", "learned complex beamformer over aligned hydrophones"),
    ("7 fusion", "whisper_lora_fusion_2k", "dasanchor + demucs_m4_aligned as 6th source"),
    ("7 fusion", "whisper_lora_fusion_v2_2k", "array_v2 + demucs_m4_aligned as 6th source"),
]

ABLATION_NOTES = """
## What each step buys (paired bootstrap, 1000 utterance resamples; * = 95% CI excludes 0)

All differences are in WER points. Full CSVs are in `compare_*.csv`; the narrative is in `final_notes.md`.

1. **Array baselines vs raw h0:** delay_and_sum is better than raw at every point (0 dB: −13.0 seen, −27.1 unseen).
   - best_single_hydrophone is an oracle (fewest errors per example), so it is optimistically biased.
2. **Learned enhancers:**
   - On h0 alone, the dns64 fine-tunes give little (demucs_asr is the best h0 enhancer).
   - `demucs_m4` fails on the held-out array: 101% at unseen 0 dB, caused by the black array's alternating polarity.
   - Channel alignment repairs it: demucs_m4_aligned beats delay_and_sum at all unseen SNRs.
   - **The alignment was designed after seeing test_unseen.**
3. **Recognizer adaptation (LoRA on raw h0):**
   - whisper_lora_2k vs raw: −9.8 / −19.0 at 0 dB (seen / unseen).
   - Encoder-only and encoder + decoder adapters are tied.
   - 7133 utterances help a little over 2000.
4. **Cascades:**
   - Retraining the adapter on the enhancer's own output pays: cascade_m4a_2k vs m4_aligned + lora_2k is significant at seen 0/10 and unseen 0/5 dB.
   - **The key comparison:** cascade_m4a_2k vs DAS + enc_das_2k, 3 seeds:
     - mean −4.6 / −2.1 at unseen 0 / 5 dB, significant on every seed;
     - −2.2 / −1.6 / −1.0 at seen 0 / 5 / 10 dB.
   - With matched adapter types (DAS + das_2k, encoder + decoder, 1 seed), unseen 0 dB is −3.2*.
5. **Learned array front ends** (all with an encoder LoRA, all fed the array):
   - **array_2k** (attention over 4 log-mels, residual on h0) is worse than DAS + enc_das_2k on all 3 seeds (unseen 0 dB +7.0 to +9.7*).
   - **array_das_2k** adds a DAS token but keeps the h0 anchor: no gain.
   - **dasanchor** (residual on the DAS log-mel) ties DAS + enc_das_2k on 3 seeds, and its hydrophone tokens are unused.
   - **array_v2** is best on test_seen (44.4 at 0 dB; −5.0* vs DAS + enc_das_2k, −3.9* vs the cascade).
     - It has no gain on test_unseen; its controls show the hydrophone selection does not transfer to the held-out array.
   - **cbf** (complex beamformer): its learned weights equal the 1/4 initialization; it ties DAS + enc_das_2k.
6. **Fusion** (dasanchor + a demucs_m4_aligned token):
   - It uses the Demucs token (demucs2das control +2.6* at unseen 0 dB).
   - It stays behind the plain cascade on test_unseen (+3.0* at 0 dB).

Seeds: `_s2` / `_s3` repeats exist for enc_2k, array_2k, enc_das_2k, dasanchor and cascade_m4a_2k; everything else is single-seed (230).
"""


def ablation_markdown(rows):
    by = {}
    for r in rows:
        by.setdefault(r["method"], {})[(r["split"], r["snr_db"])] = r
    cols = sorted({(r["split"], r["snr_db"]) for r in rows}, key=lambda k: (k[0], float(k[1])))
    head = "| stage | method | what | " + " | ".join(f"{sp[5:]} {s} dB" for sp, s in cols) + " |"
    lines = [head, "|---" * (len(cols) + 3) + "|"]
    for stage, m, what in ABLATION:
        if m in by:
            lines.append(f"| {stage} | {m} | {what} | " +
                         " | ".join(cell(by[m][c]) if c in by[m] else "" for c in cols) + " |")
    return "\n".join(lines) + "\n"


def ablation_csv_rows(rows):
    """ablation_table.csv rows (milestone columns: WER as fractions), one per ABLATION method x test split."""
    by = {}
    for r in rows:
        by.setdefault((r["method"], r["split"]), {})[r["snr_db"]] = r
    out = []
    for stage, m, what in ABLATION:
        for sp in SPLITS:
            d = by.get((m, sp))
            if not d:
                continue
            out.append({"step": stage, "method": m, "split": sp,
                        **{f"wer_{s}db": f"{d[s]['wer'] / 100:.4f}" if s in d else "" for s in ("0", "5", "10", "20")},
                        "n_seeds": d[next(iter(d))]["n_seeds"], "what": what})
    return out


def main():
    results = list(csv.DictReader(open(ROOT / "results" / "results.csv")))
    rows = final_rows(results)
    with open(ROOT / "results" / "final_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows({k: (f"{v:.2f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    head = ("# Final table: test WER (%), families combined\n\n"
            "Single-seed cells: WER [95% bootstrap CI over utterances]. Multi-seed cells: mean ± SD over seeds "
            "(n = number of seeds; per-seed values and min–max in `final_table.csv`). Methods are sorted by 0 dB WER, worst first. "
            "`a+b` = audio from method a, recognized by b. Generated by `scripts/report_tables.py`.\n\n"
            "Rows ending in `_h0copy`, `_dascopy`, `_das123`, `_demucs2das`, `_feoff`, `_winit` or `_mismatch` are evaluation-only "
            "controls of the model named before the suffix. `clean_target*` and `channel_only` are reference conditions. "
            "`best_single_hydrophone` is an oracle (chosen per example by fewest errors), so it is optimistically biased. "
            "The alignment in `demucs_m4_aligned` (and in `whisper_lora_cbf_2k`'s input) was designed after seeing test_unseen.\n")
    (ROOT / "results" / "final_table.md").write_text(head + to_markdown(rows))
    (ROOT / "results" / "ablation_table.md").write_text(
        "# Ablation: from raw hydrophone 0 to learned array front ends and fusion\n\n"
        "Test WER (%), families combined. Single seed: WER [95% CI]; multi-seed: mean ± SD (n seeds). "
        "Stages build up as in the report; paired differences are in `final_notes.md` and `compare_*.csv`.\n\n"
        + ablation_markdown(rows) + ABLATION_NOTES)
    abl = ablation_csv_rows(rows)
    with open(ROOT / "results" / "ablation_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(abl[0]))
        w.writeheader()
        w.writerows(abl)
    print(f"{len(rows)} rows, {len({r['method'] for r in rows})} methods", file=sys.stderr)


if __name__ == "__main__":
    main()
