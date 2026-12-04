# Morning summary: laptop overnight queue (2026-12-04)

**The queue ran clean: all six items trained and were handed to AWS by 03:40 PT, with no GPU errors and nothing near the cutoff. On val,
nothing beats the delay-and-sum or aligned-Demucs cascades by a clear margin. The best single numbers are array_v2 (19.88%) and the aligned-Demucs
cascade (20.43 ± 0.11 over 3 seeds), against delay-and-sum → enc_das_2k at 21.18 ± 0.37. Only array_v2 measurably uses the individual hydrophones.**

No test set was read on the laptop; all numbers are val WER on all 200 utterances. "Best" is the checkpoint handed off, chosen by val WER;
"mean" is the mean of the three evaluations at steps 124 / 248 / 372.

Names used below:
- **das** = the delay-and-sum baseline output;
- **m4a** = demucs_m4_aligned, i.e. Demucs on the 4 aligned hydrophones;
- **enc_das_2k** = an encoder-only LoRA adapter trained on das, the key bar.

## 1. whisper_lora_array_dasanchor_2k seeds: the 4 hydrophones + das tokens, correction added to das's log-mel
| model | best: mean ± SD (seeds 230 / 231 / 232) | mean of evals |
|---|---|---|
| dasanchor | 20.89 ± 0.26 (20.61 / 20.93 / 21.12) | 22.04 ± 0.50 |
| das → enc_das_2k | 21.18 ± 0.37 (20.77 / 21.26 / 21.50) | 22.22 ± 0.83 |

**Controls:** replacing h1–h3 with das copies changes WER by ≤ 0.14 on all three seeds. Turning the front end off costs 1.2 / 6.3 / 0.3 points.

dasanchor ties enc_das_2k within the seed spread and does not use the hydrophones. It reduces to das → adapter, plus a learned correction of das's log-mel.

## 2. whisper_lora_cascade_m4a_2k seeds: encoder + decoder LoRA trained on m4a outputs
| model | best: mean ± SD (230 AWS / 231 / 232) | mean of evals |
|---|---|---|
| m4a → cascade_m4a_2k | **20.43 ± 0.11** (20.37 / 20.56 / 20.37) | 21.28 ± 0.94 |
| das → enc_das_2k | 21.18 ± 0.37 | 22.22 ± 0.83 |

**Checks:**
- **Fairness on the laptop:** reproduces AWS's 22.849% exactly.
- **Train losses** match the AWS seed within 0.01.
- **Reloads** reproduce exactly.

The cascade leads seed by seed by 0.4–1.1 points, but its adapter type differs. Item 3 controls for that.

## 3. whisper_lora_das_2k: das → encoder + decoder LoRA, the same adapter type as the cascade
| model (seed 230) | evals 124 / 248 / 372 | best |
|---|---|---|
| das → das_2k (enc + dec) | 22.61 / 22.07 / 27.06 | 22.07 |
| das → enc_das_2k (enc) | 27.49 / 20.77 / 21.23 | 20.77 |
| m4a → cascade_m4a_2k (enc + dec) | 21.12 / 20.37 / 25.60 | 20.37 |

- **Same adapter type:** the m4a cascade beats the das cascade by 1.7 points.
- **das input:** the encoder-only adapter is better. Encoder + decoder overfits in epoch 3: train loss 0.19 against 0.34, and WER jumps at step 372.

## 4. whisper_lora_array_v2_2k: dasanchor + shared normalization, ±5-frame context and gated source selection
| model (seed 230) | evals | best | h1–h3 → das | front end off |
|---|---|---|---|---|
| **array_v2** | 22.01 / 20.26 / 19.88 | **19.88** | 21.20 (+1.32) | 21.66 |
| dasanchor | 25.17 / 20.61 / 20.88 | 20.61 | 20.74 (+0.13) | 21.85 |

**Gate:** 0.73 after training (0 at init; 0.19 by pilot step 31).

**Selection weights:**
- all val, h0 / h1 / h2 / h3 / das: 0.23 / 0.20 / 0.20 / 0.22 / 0.16;
- they vary little with SNR (h0 is highest near 10 dB);
- in the pilot they had not moved (0.200 ± 0.001).

It is the first array model that uses the hydrophones (+1.32 when they're replaced), and the best val number tonight. But it is one seed, and only 0.73 better than dasanchor.

## 5. Fusion branch: whisper_lora_fusion_2k (dasanchor's design + an m4a token)
**Which branch, and why:**
- **Your rule:** the improved design is used for fusion only if array_v2 beats dasanchor's 20.61 by ≥ 1.0 point (i) AND the h1–h3 control costs ≥ 0.8 (ii).
- **(i) fails:** 19.88 is 0.73 better. **(ii) holds:** +1.32.
- So fusion uses dasanchor's original design (`logs/fusion_branch.json`).

| model (seed 230) | evals | best | m4a token → das | h1–h3 → das |
|---|---|---|---|---|
| fusion_2k | 22.34 / 20.69 / 21.26 | 20.69 | 22.28 (+1.59) | 20.80 (+0.11) |
| dasanchor | 25.17 / 20.61 / 20.88 | 20.61 | – | 20.74 |

The model relies on the Demucs token, but gains nothing over dasanchor. It is also no better than the plain m4a cascade (20.37). The small correction on the das anchor seems to cap what a better source can add.

## 6. whisper_lora_cbf_2k: learned complex beamformer on aligned hydrophones (replaced whisper_lora_enc_das_v2)
| model (seed 230) | best |
|---|---|
| mean of aligned channels → plain Whisper (= init) | 23.87 (das → plain: 25.36) |
| **cbf_2k** (evals 21.96 / 20.74 / 24.60) | **20.74** |
| control: weights frozen at 1/4, same adapter | 20.58 |
| control: h0 copied into all 4 | 28.57 |
| das → enc_das_2k | 20.77 |

The learned weights add nothing, and the frozen 1/4 weights are as good. Per-utterance alignment + averaging is a better plain front end than delay-and-sum (−1.5 points). After adaptation it ties enc_das_2k.

## What didn't finish or failed
- **Nothing failed overnight.** The one GPU crash (`cudaErrorUnknown`) was at 00:05, before the queue, in dasanchor seed 230: it resumed from the step-124 checkpoint and is recorded in its README.
- **whisper_lora_enc_das_v2** (original item 6) was not run, because you replaced it. Its delay-and-sum preprocessing was stopped at 5800/7138 and is unused.
- The GPU has been idle since 03:40: the queue was exhausted, and I started nothing outside it.

## Caveats for the report
- Items 3–6 are single-seed, and val has 200 utterances: differences under about 1 point are within noise. The best checkpoints are selected on that same val set,
  so they are optimistic. The test sets (scored on AWS) decide.
- array_v2 and the gate: the gate has its own lr (1e-2), because Adam would cap a scalar at about 0.04 in 372 steps at the front end's 1e-4. The
  "shared normalization" changes only Whisper's max − 8 floor, because Whisper's log-mel is absolute.
- cascade_m4a seeds: seed 230 is from the T4 and 231/232 from the laptop. The losses agree, so the spread should not include a hardware effect.
- cbf and fusion need new AWS inputs: aligned test rx from `scripts/align_rx.py`, and a 6-channel `rx_das_m4a` input; both are specified in the READMEs.
- Several encoder + decoder runs, and cbf, jump at step 372: selecting by val WER hides this, but it is worth a sentence in the report.
