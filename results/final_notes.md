# Final report notes

Every test number below comes from `scripts/evaluate.py` (Whisper `small.en`, greedy, English
normalizer, corpus WER, 1000 paired utterance resamples, 95% intervals). Test sets were read only
for final scoring. Schedule: start 2026-12-02 19:45 PT; training cutoff 2026-12-04 07:45 PT;
results freeze 2026-12-04 11:45 PT.

## P0 / P0+ — data generation (laptop)

### P0: regenerated with chirps (`data/processed_v2/`)
- Step 9 now also saves `{id}_chirp.flac`: received chirp plus its multipath tail, all M = 4
  hydrophones, 16 kHz, 8960 samples (0.5 s chirp + `alignment.gap_guard_s` = 60 ms) starting at
  the detected chirp lag, so it ends where `_gap` starts. Same `rx_gain` as `_rx`/`_gap` (still
  computed from rx + gap only). New metadata columns, appended last: `chirp_path`, `chirp_peak`,
  `chirp_clipped`.
- Every regenerated `_rx`, `_gap` and `_clean` is byte-identical (SHA-256) to `data/processed/`,
  and all original metadata columns match except `elapsed_s` (`scripts/verify_regenerated.py`):
  test_seen 800, test_unseen 800, val 200, train 2000 examples. Chirps clipped: 0 / 3800.
- `data/processed/` is unchanged; `processed_v2/` sits alongside it (used only for chirp-conditioned
  and larger-dataset runs).

### P0+: more training utterances
- train-clean-100 utterances in 3–12 s not in the original 2000: **5140** (11.6 h, 251 speakers),
  short of the +6000 target, so batches of 2000, 2000, 1140 (`manifests/train_extra.csv`,
  seeded shuffle, appended to `manifests/train.csv`; existing examples never regenerated).
- **Exclusions:** 2 utterances whose clean target would clip in PCM_16 at the fixed −30 dBFS RMS
  (peak ≥ 1, crest factor > 30 dB): `27-124992-0065` (peak 1.072, batch 1) and `8609-262281-0036`
  (peak 1.001, batch 2). Screened over all 5140; the original 2000 peak at 0.907. Dropped after
  the shuffle (no other utterance changes batch): batches 1999, 1999, 1140 = 5138 new utterances.
  Clean-target definition unchanged (`extra_train.exclude_ids` in `configs/data.yaml`).
- **Extra channel runs (training only):** purple_5, yellow_5, blue_3, used only by P0+ batches
  (family uniform, then run uniform over 3 runs per family). val, test_seen (original 6 runs),
  test_unseen and the original 2000 train examples use the original runs. Each example's run is
  its `channel` column. Inventory of the new files matches `results/channels.csv`; yellow_5 delay
  spread 55 ms (previous max 45 ms) is still inside the 60 ms gap guard.
- Alignment failures are kept on disk (`align_fail` only marks them); every flagged P0+ example is
  listed in the batch reports to exclude from training.

## P1a — ASR-aware loss (`demucs_asr`), AWS

### What ran
- **Loss:** `L = L_ASR + λ·L_STFT`, λ = 0.1.
  - `L_ASR` is the mean squared difference of frozen Whisper `small.en` encoder features (the
    evaluator's own weights). It runs through a differentiable float32 log-mel, with Whisper's
    max−8 dB clamp taken per example.
  - Output and target are each scaled to −30 dBFS before the log-mel.
  - `L_STFT` is the existing RMS-normalized multi-resolution STFT magnitude loss. The level tie
    (`LevelTied`) is kept. Code: `src/asr_loss.py`, `scripts/train_demucs.py --section train_asr`.
- **Short crops:** the 4 s crop gives 200 encoder tokens. The encoder runs with its position table
  trimmed to 200 entries, and the same trimmed pass is used for the output and the target.
  Evaluation uses standard, unmodified Whisper.
- **Training:**
  - Initialized from `dns64`, full fine-tuning (33,533,569 parameters), Adam at lr 1e-5.
  - Batch 32 of 4 s crops, train split (2000 utterances), hydrophone 0.
  - float16 autocast with GradScaler. The T4 has no fast bfloat16; this was approved. The level
    tie, RMS scaling, log-mel and losses run in float32 outside autocast.
- **Pilots** (15 min each, full train set, val WER on the fixed 50-utterance subset):

  | λ | best val WER (n=50) | last check (epoch 12) |
  |---|---|---|
  | **0.1** | **30.1%** (epoch 10) | 32.6% |
  | 1 | 33.0% (epoch 8) | 34.4% |

- **Full run** (tmux `demucs_asr`, 2026-12-03 04:37–07:51 UTC, stopped by the time budget):
  - 112 epochs, about 57 s per epoch plus about 95 s per val-WER check on all 200 val utterances.
  - `best_wer.pt` = **epoch 110, val WER 31.1%** (n=200). For reference, raw val is 36.0%,
    zero-shot 57.9% and `demucs_ft_wer` 38.2%.
  - The 2 h fallback check passed: the best val WER at 2 h was 33.2%, below 38.2%.
  - GradScaler skipped 9 steps in total: 5 at start-up back-off in epoch 1, then isolated single
    overflows.
- **Curves:** `train_curves_demucs_asr.png`. The val loss was still falling at the cutoff, and val
  WER was still drifting down (31–33% over the last 20 epochs). **The model had not converged.**

### Test results (families combined; WER %, 95% CI)

| split | SNR | raw | demucs_ft_wer | **demucs_asr** | demucs_asr − raw (paired) |
|---|---|---|---|---|---|
| test_seen | 0 | 74.0 | 90.1 | **71.8** [68.2, 75.5] | −2.2 [−5.0, +0.7] |
| test_seen | 5 | 45.5 | 58.6 | **43.5** [40.0, 46.9] | −2.0 [−4.8, +1.0] |
| test_seen | 10 | 24.0 | 32.2 | 25.1 [22.3, 27.9] | +1.1 [−0.6, +2.8] |
| test_seen | 20 | 9.3 | 10.2 | **8.9** [7.5, 10.4] | −0.4 [−1.2, +0.5] |
| test_unseen | 0 | 72.2 | 77.2 | **60.8** [55.0, 67.7] | −11.4 [−24.7, +0.7] |
| test_unseen | 5 | 34.1 | 45.6 | **32.0** [29.3, 34.9] | −2.0 [−4.2, +0.3] |
| test_unseen | 10 | 17.5 | 22.8 | 17.5 [15.0, 20.0] | −0.1 [−1.9, +1.9] |
| test_unseen | 20 | 7.4 | 7.6 | **7.0** [5.8, 8.1] | −0.4 [−1.1, +0.3] |

- **First enhancer that doesn't hurt Whisper.** The STFT-only fine-tune (`demucs_ft_wer`) was worse
  than raw at every SNR, by up to 16 points. `demucs_asr` is equal to raw or slightly better at 7
  of 8 points; test_seen 10 dB is +1.1, inside its interval. **No paired interval excludes zero**,
  so the gain over raw is not significant at 95%. The largest effect is test_unseen at 0 dB
  (−11.4 points). Its interval is wide because a few raw utterances have very large insertion
  (hallucination) errors.
- **Against the STFT-only fine-tune (paired, `compare_demucs_ft_wer_vs_demucs_asr.csv`):**
  `demucs_asr` − `demucs_ft_wer`, WER points [95% CI]:

  | SNR | test_seen | test_unseen |
  |---|---|---|
  | 0 | −18.3 [−24.7, −12.8] | −16.4 [−21.7, −9.3] |
  | 5 | −15.1 [−17.8, −12.3] | −13.6 [−16.3, −10.9] |
  | 10 | −7.1 [−9.2, −5.2] | −5.3 [−7.4, −3.2] |
  | 20 | −1.3 [−2.1, −0.5] | −0.6 [−1.5, +0.2] |

  Significant at 7 of 8 points (all but test_unseen 20 dB). The `demucs_ft_wer` audio was rsynced
  from the laptop; all 1600 files' SHA-1 match the cached transcripts and signal metrics, so no
  rescoring was needed.
- **Signal metrics:** STOI is higher than raw at every point (for example, test_seen 0 dB: 0.672
  vs 0.536). si_sdr_pc is about −2.4 dB on test_seen and −1.7 dB on test_unseen, roughly flat
  across SNR.

### Deviations, caveats, surprises
- **Summary of the two main caveats:** (1) P1a stopped at the time budget (112 epochs, 3 h 14 min
  of training) **before converging**; val loss and val WER were still improving. (2) The
  trimmed-feature check measured median relative gap **0.33** and cosine **0.94** against the
  standard 30 s pass, outside the stated tolerance (details below).
- **Feature-gap tolerance is not met.** Stated tolerance: median relative L2 ≤ 0.10 and
  cosine ≥ 0.99 between the trimmed 4 s pass and the standard 30 s pass on the same 200 tokens.
  - Measured on 22 val crops (`asr_feature_gap.csv`): median relative L2 0.33 (max 0.37),
    cosine 0.94.
  - For scale, the clean-vs-received gap the loss closes is 0.66, and float16 adds 0.0014.
    Against the crop's tokens inside the full utterance the gap is 0.57.
  - So `L_ASR` matches features of a *trimmed* encoder, not exactly what the evaluator sees. It
    helped anyway.
- **Pilot subset vs. full set.** The pilots' 50-utterance val subset gives lower WERs than all 200
  (epoch 10 with the same configuration: 30.1% on n=50 in the pilot vs 39.8% on n=200 in the full run). λ was chosen on n=50, as the spec says.
- **Batch 32** rather than the maximum that fits (about 48). Throughput levels off at 32
  (42 crops/s), and 32 keeps headroom for val-WER decoding.
- **Pilots used the full train set,** not a subset: an epoch is about 57 s, so 15 min gave 12
  epochs.
- **Environment:** AWS uses the DLAMI `/opt/pytorch` env (torch 2.14.1+cu130, unchanged).
  `denoiser` was installed with `--no-deps` (approved) and `pytest` was added.
- **Code review** (fresh reviewer on the whole P1a diff): no critical findings. Deferred minors:
  - an all-skipped epoch would log NaN train loss;
  - an fp16 overflow during validation is not counted;
  - resume doesn't check the saved config;
  - resuming a pre-P1a log appends rows under the old header;
  - there's no `best_wer.pt` if a run stops before epoch 2.
- **GPU time:** about 4.2 h of the 5 h budget (measurements, two pilots, full run, scoring).
- **P0+ result (2026-12-03 02:11):** 5138 new training examples (11.55 h), all verified
  (original 2000 still byte-identical; every new example has rx/gap/clean/chirp) and rsynced to
  `aws:~/data/processed_v2/train/`. Train in `processed_v2` now: **7138 examples, 16.05 h**.
  Chirps clipped: 0 / 7138; truncated: 0. Runs (P0+ only): blue_1 604, blue_2 577, blue_3 578,
  purple_3 582, purple_4 571, purple_5 555, yellow_1 588, yellow_4 551, yellow_5 532.
- **Alignment-flagged P0+ examples (exclude from training):** `198-126831-0046` (purple_4,
  −4.7 dB), `328-129766-0070` (blue_1, −4.5 dB), `4214-7146-0019` (purple_4, −4.2 dB),
  `6925-80680-0053` (blue_3, −4.2 dB); all corr peak 0.13–0.15, at the bottom of the SNR range.
  (The original 2000 train examples contain 1 flagged example, as before.)

## P1b — Noise-gap FiLM conditioning (`demucs_film_noise`), AWS

### What ran
- **Model:** dns64 with FiLM after each of its 5 encoder layers (`src/film.py`).
  - FiLM: `h' = γ(z) ⊙ h + β(z)` per channel. `z` is a 64-d embedding of the example's saved `_gap`
    (hydrophone 0, 3040 samples = 190 ms), from a 3-layer strided 1-D CNN, mean-pooled.
  - γ/β are linear layers initialized to γ = 1, β = 0. Checked: the output at initialization
    equals dns64 exactly (max difference 0.0), and epoch 0 val WER is 57.9%, the same as zero-shot.
  - **Extra parameters: 348,576** (33,882,145 trainable in total).
  - The gap is divided by the same `floor + std(input)` Demucs uses on its input, so `z` sees the
    noise level *relative to* the received signal. This was my design choice.
- **Training:** the P1a configuration (`train_film_noise` merges `train_asr`).
  - Loss `L_ASR + 0.1·L_STFT`, level tie, init dns64, full fine-tuning, fp16 + GradScaler, batch
    32, 4 s crops, the original 2000 train utterances, hydrophone 0.
  - **Deviation:** the new parameters (noise encoder, γ/β) use lr 1e-4 (`film_lr`). The dns64
    parameters stay at 1e-5 as in P1a; at 1e-5 the new parameters, which start from zero, would
    barely move. The log's `lr` column shows only the Demucs lr.
- **Time budget = P1a's** (user instruction): the same 193 min `--stop-at` window as the P1a full
  run (tmux `demucs_film_noise`, 2026-12-03 19:19–22:34 UTC). It ran 110 epochs (P1a: 112).
- **Pilot:** 12 min, 500 train utterances, val WER on n=50 (`train_log_demucs_film_noise_pilot.csv`).
  - The loss fell, memory fit (10 GB of 16), and the level was stable.
  - Val WER reached 30.5% on n=50; `film_dev` rose 0 → 0.015.
- **Checkpoint:** `best_wer.pt` = **epoch 72, val WER 30.9%** (n=200).
  - Epochs 98 and 106 tie at 30.9%; the first is kept.
  - P1a: 31.1%. Raw: 36.0%.
- **GradScaler:** 7 skipped steps in total.
- **GPU time:** about 4.0 h of the 4 h budget (pilot, full run, scoring of both variants).

### Is the gap used? (`film_dev` = mean |γ−1| + |β| on val)
It grows steadily but stays small:
- 0.009 (epoch 2), 0.023 (epoch 10), 0.056 (epoch 70), 0.063 (epoch 110).
- That is about 6% modulation of the encoder activations.

### Test results (families combined; WER %, 95% CI)

| split | SNR | raw | demucs_asr | **demucs_film_noise** | mismatched gap |
|---|---|---|---|---|---|
| test_seen | 0 | 74.0 | 71.8 | **68.9** [65.5, 72.3] | 69.4 |
| test_seen | 5 | 45.5 | 43.5 | **42.2** [38.9, 45.3] | 43.7 |
| test_seen | 10 | 24.0 | 25.1 | **23.8** [21.0, 26.6] | 24.5 |
| test_seen | 20 | 9.3 | 8.9 | 8.9 [7.5, 10.4] | 9.9 |
| test_unseen | 0 | 72.2 | **60.8** | 64.6 [56.2, 75.3] | 64.5 |
| test_unseen | 5 | 34.1 | 32.0 | 32.2 [29.4, 35.4] | 31.0 |
| test_unseen | 10 | 17.5 | 17.5 | **16.3** [14.2, 18.4] | 16.8 |
| test_unseen | 20 | 7.4 | 7.0 | 7.2 [6.0, 8.5] | 7.5 |

Paired differences, WER points [95% CI]:

| split | SNR | film − raw | film − demucs_asr | mismatch − film |
|---|---|---|---|---|
| test_seen | 0 | **−5.2** [−7.7, −2.6] | **−2.9** [−5.5, −0.6] | +0.5 [−1.3, +2.3] |
| test_seen | 5 | **−3.4** [−6.0, −0.8] | −1.3 [−3.5, +1.0] | +1.5 [−0.1, +3.1] |
| test_seen | 10 | −0.1 [−1.9, +1.7] | −1.2 [−2.6, +0.2] | +0.7 [−0.9, +2.3] |
| test_seen | 20 | −0.4 [−1.2, +0.5] | +0.0 [−0.5, +0.5] | **+1.0** [+0.4, +1.5] |
| test_unseen | 0 | −7.6 [−22.3, +7.1] | +3.8 [−1.3, +12.5] | −0.1 [−11.0, +10.2] |
| test_unseen | 5 | −1.8 [−3.8, +0.2] | +0.2 [−1.4, +1.8] | −1.2 [−2.3, −0.0] |
| test_unseen | 10 | −1.2 [−2.8, +0.4] | **−1.2** [−2.6, −0.1] | +0.6 [−0.2, +1.3] |
| test_unseen | 20 | −0.2 [−0.8, +0.4] | +0.2 [−0.2, +0.6] | +0.4 [+0.0, +0.8] |

Against `demucs_ft_wer`, `demucs_film_noise` is lower at all 8 points (−0.4 to −21.2), significant
at 7 (`compare_demucs_ft_wer_vs_demucs_film_noise.csv`).

- **First significant gain over raw:** test_seen at 0 dB (−5.2) and 5 dB (−3.4).
  - No other point is significant.
  - The test_unseen 0 dB interval is very wide (a few raw hallucinations, as in P1a).
- **Against `demucs_asr` (the previous ablation step):** small and mixed.
  - Better at 0 dB seen (−2.9) and 10 dB unseen (−1.2), both significant.
  - Worse but not significant at 0 dB unseen (+3.8).
  - On val the two are tied (30.9% vs 31.1%).
- **Mismatched-probe control:** swapping in another utterance's gap costs only 0–1.5 points.
  - Matched is better at 6 of 8 points, but significantly so only at 20 dB, and marginally:
    seen +1.0, unseen +0.4 with a lower bound of 0.0.
  - At unseen 5 dB the mismatched gap is slightly better.
  - **So most of P1b's difference from `demucs_asr` does not depend on the gap's content.**
    The model uses the gap only weakly, consistent with the small `film_dev`.
  - The rest of the difference likely comes from the other changes in this run: a different
    training trajectory, the 348k extra parameters at 10× lr (the γ/β biases are an
    *unconditional* per-channel affine), and noisy val-WER selection.
- **What the control measures:** donors are drawn from a different utterance anywhere in the split
  (`mismatch_seed` 2311, `donors.csv`). A donor gap therefore changes both the noise-level cue and
  the noise shape; this control cannot separate the two.

### Caveats, surprises
- **Val WER is spiky** (`train_curves_demucs_film_noise.png`). Epochs 12, 30, 68 and 110 jump to
  about 37% while the val loss falls smoothly; most likely a few utterances fall into Whisper
  repetition loops. Selecting by val WER on 200 utterances therefore carries about ±1 point of
  noise, which is the same size as the P1a vs P1b difference.
- **Not converged** at the time budget: val loss was still falling at epoch 110, as in P1a.
- **Gap normalization:** training divides the gap by the std of the 4 s crop, while inference
  divides by the std of the whole utterance. This is the same kind of mismatch Demucs's own input
  normalization has.
- **Code review** (fresh reviewer, before the full run): no critical findings. The Important
  finding was that `film_dev` was small in the pilot; I kept it as a monitored risk rather than
  retuning. Deferred minors:
  - the log `lr` column omits `film_lr`;
  - the crop-std vs utterance-std gap normalization above;
  - the mismatch control conflates level and shape;
  - one GPU sync per forward for `film_dev`;
  - `--stop-at` is HH:MM on the same day.
