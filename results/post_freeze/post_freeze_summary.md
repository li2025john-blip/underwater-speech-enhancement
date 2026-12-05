# Post-freeze summary (AWS), 2026-12-04

Interim version 23:30 UTC; **final version 00:45 UTC Dec 5 (16:45 PT), all scoring finished at 00:19 UTC.**
**Exploratory, after the results freeze (19:45 UTC): no retraining, no design changes, frozen results files untouched.**
Everything here lives in `results/post_freeze/`.

**On the second held-out family (pink), the learned array front end `array_v2` is the best system on every seed.**
At 0 dB it beats the cascade by 5.4–8.9 points and delay-and-sum → enc_das_2k by 7.8–9.3 points, significant on all 3 seeds.
**The cascade's advantage over delay-and-sum → enc_das_2k on black (−3.9 to −5.5 at 0 dB) does not transfer to pink:** there the two
are tied on every seed and SNR. So which system is best on an unseen array depends on the array: with one held-out family
(black) we had concluded the cascade generalizes best; with two, no system wins on both.
**The controls show array_v2 really uses the extra hydrophones on pink** (replacing h1–h3 by delay-and-sum copies costs
5.1–6.2 points at 0 dB, significant on all seeds), as on the training families, but **not on black** (≤ 1 point), whose 4
hydrophones are nearly identical once aligned (correlation 0.99).

Numbers are test WER (%), families combined, at 0 / 5 / 10 / 20 dB. "Seen" = test_seen (training families), "black" = test_unseen,
"pink" = test_unseen_pink. 3-seed rows are mean ± SD (seeds 230 / 231 / 232). Paired differences are in points; * = the 95%
paired-bootstrap CI (1000 utterance resamples) excludes 0.

## Experiments finished

**1. New test set: `test_unseen_pink`** (laptop-generated, QA'd and SHA-256-verified, see `final_notes.md` post-freeze section).
pink_1: moored, fc 6 kHz, B 4 kHz, 200 ms delay spread, 57 s run, hydrophones 0–3. Same 200 test-clean
utterances × 4 SNRs as test_unseen (clean targets byte-identical), new channel draws. 0 alignment failures, measured SNR = requested.
Every system was scored exactly as on test_unseen (same checkpoints, inputs, decoding, normalizer; `evaluate.py --data
data/processed_v2 --splits test_unseen_pink`).

**2. Pink, all requested systems:**

| system | pink 0 / 5 / 10 / 20 | (black, frozen, for reference) |
|---|---|---|
| raw h0 → Whisper | 86.3 / 52.0 / 28.9 / 11.0 | 72.2 / 34.1 / 17.5 / 7.4 |
| delay-and-sum → Whisper | 65.3 / 38.0 / 22.3 / 9.7 | 45.1 / 24.1 / 12.3 / 6.4 |
| demucs_m4_aligned → Whisper | 63.2 / 36.5 / 22.2 / 9.7 | 40.7 / 21.5 / 10.7 / 5.8 |
| whisper_lora_2k on raw | 73.2 / 43.2 / 23.6 / 10.0 | 53.2 / 28.2 / 15.9 / 6.7 |
| demucs_m4_aligned → cascade_m4a_2k (3) | 55.9±1.2 / 32.4±1.3 / 19.3±0.6 / 9.3±0.2 | 33.4±0.5 / 17.7±0.2 / 9.7±0.4 / 5.4±0.1 |
| delay-and-sum → enc_das_2k (3) | 56.8±0.2 / 33.0±0.4 / 20.9±3.6† / 9.0±0.3 | 38.0±0.3 / 19.8±0.7 / 10.7±0.6 / 5.7±0.1 |
| array_dasanchor_2k (3) | 57.6±1.6 / 32.7±0.9 / 19.1±1.1 / 9.2±0.1 | 37.0±0.1 / 19.6±0.2 / 11.1±0.3 / 5.8±0.1 |
| **array_v2_2k (3)** | **48.3±0.9 / 27.8±0.5 / 15.2±0.5 / 8.2±0.4** | 37.6±0.8 / 19.3±0.4 / 11.0±0.3 / 5.7±0.2 |

Pink is harder than black for every system (raw +14 points at 0 dB). † one runaway transcript, see Caveats.

**3. Key comparison on pink, seed by seed: cascade − (delay-and-sum → enc_das_2k)**

| seed | 0 dB | 5 dB | 10 dB | 20 dB |
|---|---|---|---|---|
| 230 | −0.1 | +0.4 | −5.5† | +0.6 |
| 231 | −0.4 | −0.6 | +0.7 | −0.2 |
| 232 | −2.3 | −1.6 | −0.1 | +0.6 |

No cell is significant. On black the same pairs were −4.5* / −3.9* / −5.5* at 0 dB (frozen).

**4. array_v2 seed repeats (seeds 231, 232; laptop handoff `whisper_lora_array_v2_2k_s2/_s3`).** Val check on AWS: 20.39% and
20.37% (laptop 20.45 / 20.37). 3-seed means: seen **45.5±1.1 / 24.9±0.2 / 13.4±0.3 / 7.5±0.7**, black 37.6±0.8 / 19.3±0.4 /
11.0±0.3 / 5.7±0.2, pink as above. Paired, seed by seed (230 / 231 / 232):

| array_v2 − … | split | 0 dB | 5 dB | 10 dB | 20 dB |
|---|---|---|---|---|---|
| cascade | seen | −3.9* / −2.5 / −2.3* | −2.7* / −2.2 / −1.1 | −0.9 / −1.7* / −1.1 | +0.8 / −0.8 / −0.8 |
| | black | +3.2* / +4.3* / +5.2* | +1.7* / +1.6* / +1.5* | +1.0 / +1.6* / +1.3* | +0.1 / +0.3 / +0.5 |
| | pink | **−8.6* / −8.9* / −5.4*** | −5.2* / −5.1* / −3.4* | −4.6* / −4.0* / −3.7* | −0.5 / −0.9 / −1.7* |
| DAS → enc_das_2k | seen | −5.0* / −3.3 / −7.1* | −4.1* / −3.6* / −3.1* | −2.6* / −2.3* / −2.0* | +0.8 / −0.9* / −0.5* |
| | black | −1.3 / +0.3 / −0.3 | −0.3 / −1.1 / −0.1 | +0.8 / −0.2 / +0.4 | −0.4 / +0.1 / +0.2 |
| | pink | **−8.7* / −9.3* / −7.8*** | −4.8* / −5.7* / −4.9* | −10.2*† / −3.3* / −3.8* | +0.1 / −1.0* / −1.2* |

The frozen single-seed picture (best on seen, not on black) holds on all 3 seeds; pink adds a large, consistent win.

**5. Hydrophone diversity** (`hydrophone_diversity.md/.csv`; your request). Mean |corr| of h0 with h1–h3 on the received speech,
and the oracle best-single-hydrophone WER minus delay-and-sum WER (plain Whisper):

| family | corr, lag+phase aligned (all / 20 dB) | oracle − DAS, 0 / 5 / 10 / 20 |
|---|---|---|
| purple | 0.49 / 0.53 | −18.9 / −11.7 / −10.4 / −3.3 |
| yellow | 0.73 / 0.85 | +2.9 / +3.2 / −2.9 / −2.0 |
| blue | 0.69 / 0.88 | +14.9 / +7.5 / +1.9 / −0.6 |
| test_seen (all 3) | 0.63 / 0.74 | −1.9 / −1.3 / −4.3 / −2.1 |
| black | **0.86 / 0.99** | +2.0 / −0.8 / −1.3 / −1.0 |
| pink | **0.47 / 0.60** | +4.0 / +0.1 / −2.6 / −2.4 |

Black's 4 hydrophones are nearly the same signal once aligned; pink's are the least alike of any family. But picking one whole
hydrophone per utterance (even with oracle knowledge) gains nothing over delay-and-sum on pink at 0–5 dB. Pink's elements also
differ in quality: h0 / h1 / h2 / h3 = 86.3 / 79.4 / 84.9 / **94.3** at 0 dB.

**6. array_v2 controls, all 3 seeds, all three test sets** (as for the original: `_das123` = h1–h3 replaced by delay-and-sum
copies, same model; `_feoff` = the trained adapter on mono delay-and-sum, front end off). WER, mean ± SD over 3 seeds:

| input | seen | black | pink |
|---|---|---|---|
| normal | 45.5±1.1 / 24.9±0.2 / 13.4±0.3 / 7.5±0.7 | 37.6±0.8 / 19.3±0.4 / 11.0±0.3 / 5.7±0.2 | 48.3±0.9 / 27.8±0.5 / 15.2±0.5 / 8.2±0.4 |
| `_das123` | 51.7±2.6 / 27.9±0.8 / 15.2±0.7 / 7.5±0.2 | 37.9±0.4 / 20.0±0.5 / 11.1±0.3 / 5.7±0.1 | 53.8±0.4 / 31.3±0.3 / 18.3±0.1 / 8.8±0.4 |
| `_feoff` | 50.5±0.8 / 29.2±0.6 / 16.1±0.3 / 7.9±0.1 | 37.6±0.9 / 19.6±0.4 / 10.9±0.2 / 5.5±0.2 | 60.3±1.7 / 34.2±0.5 / 18.8±0.2 / 9.1±0.2 |

Cost of each control, paired, seed by seed (230 / 231 / 232):

| control | split | 0 dB | 5 dB | 10 dB | 20 dB |
|---|---|---|---|---|---|
| `_das123` | seen | +8.1* / +7.3 / +3.1* | +3.3* / +3.9* / +1.9* | +2.8* / +1.7* / +1.0* | −0.6 / +0.4 / +0.4* |
| | black | +0.8 / −0.2 / +0.2 | +0.6 / +1.0* / +0.5 | +0.1 / +0.1 / +0.1 | +0.1 / −0.1 / −0.1 |
| | pink | **+5.3* / +6.2* / +5.1*** | +3.3* / +3.6* / +3.5* | +3.2* / +2.6* / +3.5* | +0.1 / +1.0* / +0.5 |
| `_feoff` | seen | +7.0* / +3.9 / +4.0* | +4.9* / +4.5* / +3.4* | +3.3* / +2.5* / +2.4* | −0.3 / +0.6* / +0.8* |
| | black | +0.4 / −1.0 / +0.6 | +0.2 / +0.7 / +0.3 | −0.0 / −0.5 / +0.1 | −0.1 / −0.2 / −0.2 |
| | pink | **+12.9* / +11.0* / +12.2*** | +6.4* / +6.4* / +6.2* | +4.0* / +3.2* / +3.8* | +0.4 / +1.0* / +1.0* |

- **Pink: array_v2 uses h1–h3** (+5.1 to +6.2 at 0 dB on every seed), like on the training families and unlike black, where
  neither control matters (the front end has learned to stay close to delay-and-sum there, and the 4 hydrophones are ≈ identical).
- **The front end gains more than h1–h3 explain:** at 0 dB on pink, switching it off costs ≈ 12 points, of which ≈ 5.5 come
  from h1–h3; the remaining ≈ 6.5 points come from the front end with only h0 + delay-and-sum. Even `_das123` (53.8) beats the
  cascade (55.9) and delay-and-sum → enc_das_2k (56.8) on pink.

**7. array_v2 vs dasanchor** (identical inputs, anchor and recipe; differ only in v2's shared normalization, ±5-frame context
and gated per-frame selection), seed by seed:

| split | 0 dB | 5 dB | 10 dB | 20 dB |
|---|---|---|---|---|
| seen | −6.2* / −5.2* / −2.5* | −3.6* / −2.9* / −2.5* | −2.0* / −2.3* / −1.7* | −0.1 / −0.8* / −0.8* |
| black | −0.4 / +1.2 / +1.0 | −0.1 / −0.5 / −0.5 | +0.3 / −0.2 / −0.3 | −0.3 / +0.0 / +0.1 |
| pink | **−8.9* / −8.9* / −10.1*** | −5.4* / −4.9* / −4.4* | −5.2* / −3.4* / −3.0* | −0.6 / −1.0* / −1.2* |

The three v2 changes are what makes the difference on seen and pink; on black they change nothing.

## Best systems

Mean test WER over the 4 SNRs:

| system | seen | black | pink | all 12 cells |
|---|---|---|---|---|
| **array_v2_2k (3 seeds)** | **22.8** | 18.4 | **24.9** | **22.0** |
| demucs_m4_aligned → cascade_m4a_2k (3) | 24.4 | **16.6** | 29.2 | 23.4 |
| array_dasanchor_2k (3) | 25.4 | 18.4 | 29.7 | 24.5 |
| delay-and-sum → enc_das_2k (3) | 25.6 | 18.6 | 29.9 | 24.7 |
| demucs_m4_aligned → Whisper | 27.2 | 19.7 | 32.9 | 26.6 |

## What didn't finish or failed

- Nothing crashed or is pending; every requested system, seed, control and pair was scored.
- **Comparison-file overwrite (fixed, no numbers lost):** `evaluate.py --compare A B` rewrites `compare_A_vs_B.csv` for the splits
  of that call, and the original test sets and pink live under two data roots (two calls), so the pink call had replaced the
  seen/black rows. `scripts/post_freeze_compare.py` regenerated the 18 main pair files (cascade/enc_das/dasanchor/controls vs
  array_v2, cascade vs enc_das; 3 seeds) over all three test sets from cached transcripts only (a cache miss raises; no GPU). All
  192 cells that were also printed in the run logs match exactly.

## Caveats for the report

- **Post-freeze and exploratory.** Pink was added after the freeze; the array_v2 seeds 231/232 were trained after the training
  cutoff (overridden on the CLI at your request). These rows must not replace frozen results; report them as a separate section.
- **Gap/chirp:** every pink row has `gap_chirp_echo_contaminated = True` (60 ms guard < 200 ms spread; echoes ≈ 14 dB below the
  noise at 20 dB SNR). **None of the systems scored here reads the gap or the chirp** (only `wiener` and the `demucs_film_*` models
  read `_gap.flac`; no system uses `_chirp`), so this does not affect any number above.
- **† Runaway transcript:** delay-and-sum → enc_das_2k seed 230, pink 10 dB: one utterance (`4507-16021-0038`) decodes as a loop
  ("little star is little star is …", 223 errors on 6 reference words). It adds ≈ 6 points to that cell (25.0% → ≈ 18.9% without
  it) and drives the 3.6-point SD and the −5.5 / −10.2 paired cells. Corpus WER is sensitive to such loops; the other cells have none of this size.
- **One pink run (pink_1, 57 s) and the same 200 utterances as black.** Two held-out families, each one array at one site.
- **Model selection on val:** array_v2 (and every checkpoint) was chosen by val WER on the training families; pink and black were
  never used for selection. The report figure's "best front end" = array_v2 was picked by val before pink existed.
- **The oracle single hydrophone is an upper bound** (it uses the references), and it is per-utterance, not per-frame.
- **Why array_v2 wins on pink is only partly established.** It uses h1–h3 there (≈ 5.5 points at 0 dB), but not through
  utterance-level selection (the oracle single hydrophone gains nothing over delay-and-sum at 0–5 dB), and not through the DAS anchor
  (dasanchor, same inputs and anchor, is ≈ the cascade on pink). The other ≈ 6.5 points come from the front end with h0 +
  delay-and-sum alone. Which of the three v2 changes matters was not isolated (no ablation; that would need retraining).
- **Controls are not clean ablations:** `_das123` and `_feoff` feed the trained model inputs it never saw in training, so their
  costs bound, rather than measure, how much it relies on each input.

## Decisions waiting for you

1. **How to present the held-out result:** pooled over black + pink, or per family? With pink, the "best on unseen" claim
   changes from the cascade (black) to array_v2 (pink); pooled over both, array_v2 is best (22.0 vs 23.4 over all 12 cells).
2. Whether to add the pink rows / 3-seed array_v2 to the report's main table and figure, or keep them in a clearly labeled
   post-freeze section (my recommendation, since they were run after the freeze).
3. Whether a per-family breakdown of the hydrophone-diversity story belongs in the report or an appendix.