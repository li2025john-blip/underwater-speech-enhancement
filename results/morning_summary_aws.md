# Morning summary (AWS), 2026-12-04

Written at 19:05 UTC, 40 minutes before the results freeze. All scoring finished at 14:03 UTC.

**On the held-out family, the best system is the aligned 4-channel Demucs feeding a Whisper adapter trained on its output.**
Over 3 seeds it beats delay-and-sum feeding an adapter by 4.6 points at 0 dB and 2.1 at 5 dB, significantly on every seed.
**None of the five learned array front ends inside Whisper beats classical delay-and-sum on that family.**
The best of them, `array_v2`, is the best system on the training families (44.4% at 0 dB), but its gain disappears on the new array.

Numbers are test WER (%), families combined, at 0 / 5 / 10 / 20 dB. "Seen" is test_seen (training families); "unseen" is test_unseen (the held-out black family).
Paired differences are in points; * means the 95% paired-bootstrap CI excludes 0.

## Experiments finished overnight

**1. Seed repeats (3 seeds each)** of `enc_2k` (encoder-only Whisper LoRA on raw hydrophone 0), `array_2k` (learned attention over the 4 hydrophones' log-mels + encoder LoRA) and `DAS → enc_das_2k` (delay-and-sum audio → encoder LoRA trained on delay-and-sum). Mean ± SD:

| model | seen 0 / 5 / 10 / 20 | unseen 0 / 5 / 10 / 20 |
|---|---|---|
| enc_2k | 65.1±0.6 / 37.6 / 21.3 / 8.8 | 53.4±2.4 / 29.2 / 15.7 / 7.1 |
| array_2k | 56.8±1.0 / 32.0 / 17.9 / 8.3 | 46.5±1.1 / 26.2 / 14.2 / 6.9 |
| DAS → enc_das_2k | **50.6±1.8 / 28.5 / 15.7 / 7.7** | **38.0±0.3 / 19.8 / 10.7 / 5.7** |

The step-3 conclusions hold on every seed:
- array_2k is worse than DAS → enc_das_2k at 7 of 8 points on each seed.
- array_2k beats enc_2k.
- Its hydrophone-0-copy control shows the gain comes from the other hydrophones.
- Seed SDs are mostly 0.2–1 point.

**2. The key comparison over 3 seeds:** `demucs_m4_aligned → cascade_m4a_2k` vs `DAS → enc_das_2k`.
- `demucs_m4_aligned` = the 4-channel fine-tuned Demucs, run after aligning the hydrophones onto h0.
- `cascade_m4a_2k` = an encoder + decoder LoRA trained on that enhancer's output.

| | seen 0 / 5 / 10 / 20 | unseen 0 / 5 / 10 / 20 |
|---|---|---|
| cascade, mean ± SD | 48.4±0.5 / 26.9 / 14.6 / 7.8 | **33.4±0.5 / 17.7 / 9.7 / 5.4** |
| cascade − DAS → enc_das, 3-seed mean | −2.2 / −1.6 / −1.0 / +0.0 | **−4.6 / −2.1** / −1.0 / −0.3 |
| seeds significant | 1 / 0 / 1 / 0 of 3 | **3 / 3** / 1 / 0 of 3 |

The cascade's held-out-family advantage at 0 and 5 dB is significant on every seed, and it is never significantly worse anywhere.

**3. Matched adapter types:** `DAS → das_2k` uses the same encoder + decoder LoRA type as the cascade, trained on delay-and-sum. Seed 230.

| | seen 0 / 5 / 10 / 20 | unseen 0 / 5 / 10 / 20 |
|---|---|---|
| DAS → das_2k | 49.8 / 28.3 / 15.4 / 7.3 | 36.7 / 19.2 / 10.8 / 5.5 |
| cascade − DAS → das_2k | −1.5 / −0.9 / −1.3* / +0.2 | **−3.2*** / −1.4* / −0.6 / −0.2 |

With matched adapters the cascade still wins at unseen 0 / 5 dB. Adapter type alone (das_2k vs enc_das_2k on the same input) changes nothing significant.

**4. `dasanchor` (3 seeds):** the learned array front end with a delay-and-sum input added, its correction applied to the delay-and-sum log-mel.

| | seen 0 / 5 / 10 / 20 | unseen 0 / 5 / 10 / 20 |
|---|---|---|
| dasanchor, mean ± SD | 50.1±1.8 / 27.9 / 15.4 / 8.1 | 37.0±0.1 / 19.6 / 11.1 / 5.8 |
| array_das_2k (same, correction on h0; 1 seed) | 55.6 / 33.6 / 18.1 / 8.7 | 46.5 / 26.3 / 14.3 / 7.0 |

- Moving the correction onto delay-and-sum gains 5–9 points over array_das_2k.
- dasanchor then ties DAS → enc_das_2k on every seed: 2 of 24 seed × point cells are significant, one each way.
- Replacing hydrophones 1–3 with delay-and-sum copies changes ≤ 0.6 points, so the hydrophones are unused.

**5. `array_v2`** = dasanchor + shared normalization, ±5-frame context, and gated per-frame selection over the 5 inputs. Seed 230.

| | seen 0 / 5 / 10 / 20 | unseen 0 / 5 / 10 / 20 |
|---|---|---|
| array_v2 | **44.4 / 24.7 / 13.1** / 8.3 | 36.7 / 19.6 / 11.2 / 5.4 |
| array_v2 − dasanchor (seed 230) | −6.2* / −3.6* / −2.0* / −0.1 | −0.4 / −0.1 / +0.3 / −0.3 |
| hydrophones 1–3 → DAS copies: cost | +8.1* / +3.3* / +2.8* / −0.6 | +0.8 / +0.6 / +0.1 / +0.1 |

- It is the best system on the training families: it uses the hydrophones there, and its controls cost up to 8 points.
- On the held-out array that use, and the gain, disappear.

**6. Fusion** = dasanchor + the demucs_m4_aligned output as a 6th input. The laptop took this branch because array_v2 missed the 1.0-point val bar. Seed 230.

| | seen 0 / 5 / 10 / 20 | unseen 0 / 5 / 10 / 20 |
|---|---|---|
| fusion | 48.6 / 26.8 / 15.5 / 7.2 | 36.5 / 19.0 / 10.8 / 5.7 |
| fusion − cascade (seed 230) | +0.4 / −0.7 / +1.4* / −0.3 | **+3.0*** / +1.1 / +0.6 / +0.3 |

- It uses the Demucs input: replacing it with delay-and-sum costs 2.6* points at unseen 0 dB.
- It still trails the plain cascade on the held-out family.

**7. `cbf`** = a learned complex beamformer over the 4 aligned hydrophones + encoder LoRA. It replaced `enc_das_v2` at your request. Seed 230.

| | seen 0 / 5 / 10 / 20 | unseen 0 / 5 / 10 / 20 |
|---|---|---|
| cbf | 48.6 / 27.5 / 14.6 / 7.8 | 37.0 / 20.3 / 10.4 / 6.2 |
| weights reset to 1/4 (plain average) | 48.6 / 27.4 / 14.8 / 7.6 | 37.6 / 19.9 / 10.1 / 6.0 |

- The learned weights add nothing; the model is averaging plus an adapter.
- It ties DAS → enc_das_2k and is behind the cascade on unseen (+3.5* at 0 dB).

## Best systems (top 5 by mean test WER over all 8 cells)

| # | system | seeds | seen 0 / 5 / 10 / 20 | unseen 0 / 5 / 10 / 20 |
|---|---|---|---|---|
| 1 | array_v2 | 1 | **44.4 / 24.7 / 13.1** / 8.3 | 36.7 / 19.6 / 11.2 / 5.4 |
| 2 | demucs_m4_aligned → cascade_m4a_2k | 3 | 48.4 / 26.9 / 14.6 / 7.8 | **33.4 / 17.7 / 9.7 / 5.4** |
| 3 | fusion | 1 | 48.6 / 26.8 / 15.5 / **7.2** | 36.5 / 19.0 / 10.8 / 5.7 |
| 4 | DAS → lora_2k (raw-trained encoder + decoder LoRA, no retraining) | 1 | 50.4 / 27.1 / 15.0 / 7.3 | 36.7 / 18.4 / 11.1 / 6.2 |
| 5 | cbf | 1 | 48.6 / 27.5 / 14.6 / 7.8 | 37.0 / 20.3 / 10.4 / 6.2 |
| ref | raw hydrophone 0, plain Whisper | – | 74.0 / 45.5 / 24.0 / 9.3 | 72.2 / 34.1 / 17.5 / 7.4 |

The 3-seed row shows the mean; the paired differences below are seed 230.

| paired comparison | seen 0 / 5 / 10 / 20 | unseen 0 / 5 / 10 / 20 |
|---|---|---|
| array_v2 − cascade | **−3.9* / −2.7*** / −0.9 / +0.8 | **+3.2* / +1.7*** / +1.0 / +0.1 |
| fusion − cascade | +0.4 / −0.7 / +1.4* / −0.3 | +3.0* / +1.1 / +0.6 / +0.3 |
| DAS → lora_2k − cascade | +2.1 / −0.4 / +0.9 / −0.2 | +3.2* / +0.6 / +1.0 / +0.8 |
| cbf − cascade | +0.4 / +0.0 / +0.6 / +0.2 | +3.5* / +2.4* / +0.2 / +0.8* |
| cascade − raw | −25.8* / −18.1* / −9.9* / −1.7* | −38.7* / −16.2* / −7.3* / −2.0* |

- **There is no single winner.** array_v2 is significantly best on the training families at 0 and 5 dB.
- The cascade is significantly best on the held-out family at 0 dB against every other top-5 system, and it is the only multi-seed system in the top 5.

## What didn't finish or failed

- **Everything queued was scored on both test sets with its controls.** That is 6 seed repeats, plus array_das, the cascade seeds, das_2k, dasanchor and its seeds, array_v2, fusion and cbf.
- **Not delivered:**
  - `whisper_lora_enc_das_v2` was replaced by cbf, as you asked.
  - `fusion_v2` was never trained, because the branch rule picked dasanchor.
- **Skipped as instructed:** step B and P2b.
- **Two errors, both fixed and rescored:**
  - The first `enc_2k_s2` val check failed because the raw val outputs didn't exist on AWS. I generated them.
  - dasanchor's front-end-off control crashed with a KeyError on the `_feoff` name in the command line. I fixed it test-first and reran it.
- **No "ask the user" item came up.** Nothing under `data/` was overwritten; the only new folder is `data/scratch/aligned4`. No training ran on AWS, and the instance was not touched.
- **A fresh code review** of the overnight evaluator changes found nothing critical or important.

## Caveats for the report

- **Alignment designed after seeing test_unseen.** This covers demucs_m4_aligned, the cascade and its seeds, fusion, and cbf's input. The fix is generic (one lag + one phase per channel, nothing fitted on test), but adding it was not blind.
- **Adapter types differ in the key comparison:** encoder + decoder vs encoder-only. The matched comparison (das_2k) is single-seed but gives the same pattern.
- **Single seed:** array_v2, fusion, cbf, das_2k, array_das, and every Demucs enhancer. Only enc_2k, array_2k, enc_das_2k, dasanchor and the cascade have 3 seeds.
- **Oracle bias:** best_single_hydrophone picks the hydrophone with the fewest errors per example, so it is an upper bound.
- **Selection on val:** checkpoints are chosen on the same 200 val utterances, so val is optimistic. The report figure's "best learned front end" (array_v2) was chosen by val WER.
- **One held-out family** (black); no pink. Many paired tests with no multiple-comparison correction, so weigh patterns across SNRs and seeds, not single cells.
- **STOI / SI-SDR for array-input rows are hydrophone-0 metrics,** so don't compare them with enhancer rows.

## Decisions waiting for you

1. **Which system to headline.** My recommendation: the cascade as the main result (best on the held-out family, 3 seeds), and array_v2 as "best on seen arrays, does not transfer" (single seed). The report figure already shows both.
2. **Freeze is at 19:45 UTC (11:45 PT), about 40 minutes from now.** No new training is possible (the cutoff was 15:45 UTC), so array_v2 and fusion stay single-seed.
3. **`results/ablation_table.csv`** (the CLAUDE.md deliverable) still has only its 3 milestone-era rows. The full ablation is in `ablation_table.md`. Do you want the CSV regenerated from the same rows before the freeze? It takes a few minutes.

Deliverables in `results/`: `final_table.md` / `.csv`, `ablation_table.md`, `wer_vs_snr_report.png`, the "Key findings" section at the top of `final_notes.md`, and the `compare_*.csv` files.
