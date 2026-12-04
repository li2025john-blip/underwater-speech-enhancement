# Post-freeze summary (AWS), 2026-12-04 — interim

Written at 23:30 UTC (15:30 PT). **Exploratory, after the results freeze (19:45 UTC): no retraining, no design changes, frozen
results files untouched.** Everything here lives in `results/post_freeze/`. Still running: the array_v2 controls (`_das123`,
`_feoff`) for seed 232 and on pink, plus the array_v2 vs dasanchor pairs (expected done ≈ 00:50 UTC); this file will be updated.

**On the second held-out family (pink), the learned array front end `array_v2` is the best system on every seed.**
At 0 dB it beats the cascade by 5.4–8.9 points and delay-and-sum → enc_das_2k by 7.8–9.3 points, significant on all 3 seeds.
**The cascade's advantage over delay-and-sum → enc_das_2k on black (−3.9 to −5.5 at 0 dB) does not transfer to pink:** there the two
are tied on every seed and SNR. So which system is best on an unseen array depends on the array: with one held-out family
(black) we had concluded the cascade generalizes best; with two, no system wins on both.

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

**6. array_v2 controls so far** (seeds 230, 231; seen and black). Replacing h1–h3 by delay-and-sum copies (`_das123`) or switching
the front end off (`_feoff`), change vs normal at 0 / 5 dB:

| seed | seen `_das123` | seen `_feoff` | black `_das123` | black `_feoff` |
|---|---|---|---|---|
| 230 | +8.1 / +3.3 | +6.9 / +5.0 | +0.8 / +0.6 | +0.3 / +0.2 |
| 231 | +7.3 / +3.9 | +3.9 / +4.5 | −0.2 / +1.0 | −1.1 / +0.6 |

On the training families array_v2 depends heavily on the individual hydrophones; on black it barely uses them (consistent with
black's 0.99 correlation: there is nothing to select between). **The pink controls are the open question**: they show whether
the pink gain comes from using h1–h3.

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

- **Pending (running, ETA ≈ 00:50 UTC):** array_v2 `_das123`/`_feoff` for seed 232 (seen/black) and for all 3 seeds on pink;
  array_v2 vs dasanchor pairs on all three test sets.
- **Comparison-file overwrite (no numbers lost):** `evaluate.py --compare A B` rewrites `compare_A_vs_B.csv` for the splits of that
  call, so for pairs compared on the original test sets and then on pink, the CSV holds only pink. The seen/black CIs above were
  taken from the run logs; the CSVs will be regenerated from cached transcripts (CPU only) before the final commit.
- Nothing crashed; every requested system was scored.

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
- **Why array_v2 wins on pink is not established.** It is not utterance-level selection (oracle shows no gain) and not the DAS
  anchor (dasanchor, same inputs and anchor, is ≈ cascade on pink). Candidates: per-frame mixing across dissimilar elements, the
  ±5-frame context, the shared normalization. The pink controls will narrow this.

## Decisions waiting for you

1. **How to present the held-out result:** pooled over black + pink, or per family? With pink, the "best on unseen" claim
   changes from the cascade (black) to array_v2 (pink); pooled over both, array_v2 is best (22.0 vs 23.4 over all 12 cells).
2. Whether to add the pink rows / 3-seed array_v2 to the report's main table and figure, or keep them in a clearly labeled
   post-freeze section (my recommendation, since they were run after the freeze).
3. Whether a per-family breakdown of the hydrophone-diversity story belongs in the report or an appendix.
