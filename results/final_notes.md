# Final report notes

Every test number below comes from `scripts/evaluate.py` (Whisper `small.en`, greedy, English
normalizer, corpus WER, 1000 paired utterance resamples, 95% intervals). Test sets were read only
for final scoring. Schedule: start 2026-12-02 19:45 PT; training cutoff 2026-12-04 07:45 PT;
results freeze 2026-12-04 11:45 PT.

## Key findings (written 2026-12-04 14:30 UTC, after all scoring; tables in `final_table.md`, `ablation_table.md`)

All numbers are test WER in % (families combined) at 0 / 5 / 10 / 20 dB, or paired differences in points (* = 95% CI excludes 0).
"Seen" is test_seen (training families, last 30% of each run); "unseen" is test_unseen (the held-out black family).

1. **Using the array is the largest single gain.**
   - Classical delay-and-sum (lag + per-250 ms carrier-phase alignment, mean of 4 hydrophones) into plain Whisper
     improves on raw hydrophone 0 by −13.0 (seen) and −27.1 (unseen) points at 0 dB.
   - Recognizer adaptation on raw h0 (`whisper_lora_2k`) gives −9.8 / −19.0 at 0 dB.
   - The two stack: `delay_and_sum → whisper_lora_enc_das_2k` reaches 50.6 / 28.5 / 15.7 / 7.7 (seen) and
     38.0 / 19.8 / 10.7 / 5.7 (unseen). These are 3-seed means; seed SDs are ≤ 1.8.
2. **Best system on the held-out family: `demucs_m4_aligned → whisper_lora_cascade_m4a_2k`.**
   - The hydrophones are aligned per utterance onto h0 (integer lag + one complex phase), enhanced by the 4-channel
     fine-tuned Demucs, and recognized by an encoder + decoder LoRA trained on that enhancer's own output.
   - 3-seed means: 48.4 / 26.9 / 14.6 / 7.8 (seen) and **33.4 / 17.7 / 9.7 / 5.4 (unseen)**.
   - vs `delay_and_sum → enc_das_2k`, seed by seed: **−4.6 / −2.1 at unseen 0 / 5 dB, significant on every seed**.
     On seen it averages −2.2 / −1.6 / −1.0 at 0 / 5 / 10 dB, significant on 2 of 12 seed × point cells.
   - It is never significantly worse at any seed or SNR.
   - With matched adapter types (`delay_and_sum → whisper_lora_das_2k`, encoder + decoder, seed 230) the gap is
     −3.2* / −1.4* at unseen 0 / 5 dB.
3. **Retraining the recognizer on the enhancer's output matters.**
   - The same aligned enhancer with the raw-trained adapter (`demucs_m4_aligned → whisper_lora_2k`) is worse than
     the cascade-trained one: significant at seen 0 / 10 and unseen 0 / 5 dB (−5.5 to −2.3).
   - The LoRA adapters do not hurt clean speech: 3.9–4.6% against 4.3% for plain Whisper, none significant.
4. **Learned array front ends inside Whisper do not beat classical delay-and-sum feeding an adapter on the held-out family.**
   - `whisper_lora_array_2k` (attention over the 4 log-mels, residual on h0) is worse on all 3 seeds
     (unseen 0 dB: +7.0 to +9.7*). It does use the extra hydrophones: its h0-copy control loses 7 of 8 points on every seed.
   - Anchoring the residual on the delay-and-sum log-mel (`dasanchor`) is what closes the gap. dasanchor then **ties**
     delay-and-sum → adapter on 3 seeds, and its hydrophone tokens are unused (das123 control: ≤ 0.6 points).
   - `whisper_lora_array_v2_2k` (shared normalization, temporal context, gated selection) is the **best system on test_seen**:
     44.4 / 24.7 / 13.1 / 8.3 (−5.0* vs DAS → enc_das, −3.9* vs the cascade at 0 dB).
     **On test_unseen the gain vanishes.** Its hydrophone and front-end controls cost up to 8 points on seen and nothing on unseen.
     The learned selection does not transfer to the held-out array (single seed).
   - The learned complex beamformer (`whisper_lora_cbf_2k`) learns nothing beyond averaging: with the weights reset to 1/4
     it is within 0.6 points everywhere. It ties DAS → adapter and is behind the cascade on unseen (+3.5* at 0 dB).
   - Fusion (dasanchor + a demucs_m4_aligned token) uses the Demucs token (+2.6* at unseen 0 dB when it is removed).
     It still trails the plain cascade on unseen (+3.0* at 0 dB). Feeding the enhancer's output directly works better
     than adding it as one token next to a delay-and-sum anchor.
5. **Multi-channel enhancement can fail silently on a new array.**
   - `demucs_m4` (trained on the training families) collapses on the held-out array: 101 / 96 / 68 / 33% unseen.
   - Cause: the black array's alternating polarity (h1 and h3 inverted) cancels in the first convolution's near-average.
   - Per-utterance alignment repairs it (`demucs_m4_aligned` beats delay-and-sum at all unseen SNRs).
   - The log-mel array front ends are polarity-invariant and do not fail this way.
6. **Single-hydrophone enhancement gave little** (P1a/P1b).
   - The ASR-aware loss beats the STFT-loss fine-tune (`demucs_asr` vs `demucs_ft_wer`).
   - The best h0 enhancer is still worse than recognizer adaptation alone.
   - Noise-gap FiLM conditioning is not used: matched and mismatched gaps score the same.

### Caveats for the report
- **Alignment designed after seeing test_unseen.** The `align_channels` step was introduced after observing
  demucs_m4's failure on test_unseen. Every system that uses it carries this caveat:
  `demucs_m4_aligned`, `cascade_m4a_2k` (and its seeds), `fusion_2k`, and `cbf_2k` (its input).
  The fix is generic (one lag and one phase per channel; nothing fitted on test), but the choice to add it was not blind.
- **Adapter types differ in the key comparison:** encoder + decoder (cascade) vs encoder-only (`enc_das_2k`).
  - The matched delay-and-sum adapter (`das_2k`) is single-seed.
  - On the same delay-and-sum input, the two adapter types are tied on test (−1.3 to +0.4, none significant).
- **Single-seed models:**
  - recognizers and front ends: `whisper_lora_das_2k`, `array_das_2k`, `array_v2_2k`, `fusion_2k`, `cbf_2k`,
    `whisper_lora` (7133) and `whisper_lora_2k`;
  - enhancers: all Demucs enhancers.
  - Multi-seed (3 seeds): `enc_2k`, `array_2k`, `enc_das_2k`, `dasanchor`, `cascade_m4a_2k`.
  - Cascade seed 230 was trained on the T4 and seeds 231/232 on the RTX 5060; their train losses match.
- **Oracle selection bias:** `best_single_hydrophone` picks, per example, the hydrophone with the fewest errors against
  the reference. It is an upper bound for hydrophone selection, not a deployable system.
- **Model selection on val:** every checkpoint is `best_wer.pt`, chosen on the same 200 val utterances, so val numbers
  are optimistic. The report figure's "best learned front end" (array_v2) was chosen by val WER, not test.
- **One held-out family** (black); pink was never downloaded. "Unseen" means one array and one site.
- **Many paired tests, no multiple-comparison correction.** Treat a single significant cell cautiously. The claims above
  rest on patterns across SNRs and seeds.
- **0 dB corpus WER is sensitive to a few hallucinated long hypotheses** (WER > 100% on single utterances), hence the
  wide CIs at 0 dB (e.g. raw unseen [62.2, 85.2]).
- **STOI / si_sdr_pc for array, fusion and control rows are hydrophone-0 metrics.** These rows are recognizer-side
  methods (the model hears the whole array, or a control of it), and their signal columns are computed on raw h0.
  `rx_aligned` rows use aligned h0, which is identical up to rounding. Compare those columns only between enhancer rows.
- **Code review of the overnight evaluator changes:** a fresh reviewer read `evaluate.py`, `report_tables.py` and
  `plot_report.py` against the handoff READMEs. It found nothing Critical or Important. Its minor notes:
  - The transcript cache is keyed by audio, not checkpoint contents. This is harmless here; no checkpoint was retrained in place.
  - `_feoff` with a multi-channel input is unguarded. No run does this.
  - Two processes scoring the same method could share a temp file. That never happened: each `--compare` only read
    caches that were already complete.
  - The two other notes are the signal-metric semantics above and an edge case in seed pooling.
- **Nothing in the overnight queue needed a skipped "ask the user" item:**
  - no data under `data/` was overwritten;
  - the new folders are `data/scratch/aligned4` and `results/outputs/raw/val`;
  - no training was started on AWS, and the instance was not modified.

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

## P2a — LoRA-adapted Whisper (trained on the laptop; scored on AWS)

### Models (no enhancer; input = hydrophone 0 of `_rx`)

| method | adapters | training data | val WER (n=200) |
|---|---|---|---|
| `whisper_lora` | encoder + decoder: q/k/v/out (self + cross attention), fc1/fc2 | processed_v2 train, 7133 (7138 minus 5 align_fail), 9 runs | 27.41% |
| `whisper_lora_2k` | encoder + decoder (as above), 6,488,064 params | original 2000 minus 1 align_fail = 1999 (same data as `demucs_asr`) | 27.76% |
| `whisper_lora_enc_2k` | **encoder only** (q/k/v/out, fc1/fc2), 2,654,208 params | same 1999 | 28.41% |

- Shared recipe: r 16, α 32, dropout 0.05, timestamp-format targets, AdamW 5e-4, 100 warmup steps,
  cosine to 5e-5, batch 16, gradient checkpointing, bf16, 3 epochs, checkpoint by val WER.
- Training logs and curves: `train_log_whisper_lora*.csv`, `train_curves_whisper_lora*.png`.
- Fairness check (laptop): with the adapter disabled, all 200 val hypotheses are identical to plain
  Whisper.
- **Scoring:** `evaluate.py` gained named runs: `--method NAME --audio-from METHOD --recognizer KEY`,
  with `evaluation.recognizers`. Loading check on AWS: `whisper_lora` gives val 27.52% vs 27.41% on
  the laptop. The 0.11-point difference is within the 0.5-point tolerance and consistent with fp16
  decoding differences between the RTX 5060 and the T4.

### Test WER (%, families combined)

| split | SNR | raw | demucs_asr | whisper_lora_2k | whisper_lora_enc_2k | whisper_lora |
|---|---|---|---|---|---|---|
| test_seen | 0 | 74.0 | 71.8 | 64.2 | 64.5 | 61.8 |
| test_seen | 5 | 45.5 | 43.5 | 37.6 | 36.9 | 36.7 |
| test_seen | 10 | 24.0 | 25.1 | 21.0 | 21.5 | 18.6 |
| test_seen | 20 | 9.3 | 8.9 | 8.7 | 8.9 | 8.2 |
| test_unseen | 0 | 72.2 | 60.8 | 53.2 | 51.8 | 50.9 |
| test_unseen | 5 | 34.1 | 32.0 | 28.2 | 28.9 | 26.7 |
| test_unseen | 10 | 17.5 | 17.5 | 15.9 | 16.0 | 13.9 |
| test_unseen | 20 | 7.4 | 7.0 | 6.7 | 7.1 | 6.3 |

- **vs raw:**
  - `whisper_lora_2k` is significant at 0/5/10 dB on test_seen (−9.8, −8.0, −3.0) and at 0/5 dB on
    test_unseen (−19.0, −5.9).
  - `whisper_lora_enc_2k` is significant at 0/5/10 dB on both sets.
  - `whisper_lora` is significant at 7 of 8 points.
- **vs `demucs_asr`** (same 2000 training utterances): both 2k models are lower at 0/5/10 dB.
  - Significant at 0 and 5 dB on both sets: −7.6/−5.9 seen and −7.6/−3.9 unseen for `whisper_lora_2k`.
  - Also significant at 10 dB on test_seen.
  - Tied at 20 dB.
  - **Recognizer adaptation beats enhancer adaptation on the same data.**
- **Encoder-only vs encoder+decoder:** all 8 paired intervals include zero (largest +1.4). Encoder
  adaptation carries the gain; decoder adapters add nothing measurable.
- **Data size** (`whisper_lora` − `whisper_lora_2k`): lower at all 8 points by 0.4–2.5, significant
  only at 10 dB (seen −2.3, unseen −2.0).
- **Clean-target control:** each LoRA model transcribes the clean targets, against plain Whisper's
  4.31%. The two test sets share the same 200 test-clean utterances, so the numbers are identical.

  | recognizer | WER | − plain |
  |---|---|---|
  | whisper_lora | 3.92 | −0.39 [−1.07, +0.27] |
  | whisper_lora_2k | 4.47 | +0.17 [−0.77, +1.28] |
  | whisper_lora_enc_2k | 4.64 | +0.33 [−0.25, +0.87] |

  None is significant. The noisy-test gains are robustness to the channel, not learned LibriSpeech
  text style.

### Cascade without retraining: `demucs_asr + whisper_lora`

| split | 0 dB | 5 dB | 10 dB | 20 dB |
|---|---|---|---|---|
| test_seen | 67.2 | 41.8 | 22.6 | 8.6 |
| test_unseen | 54.7 | 31.9 | 16.6 | 6.6 |

It is worse than `whisper_lora` on raw audio at 6 of 8 points (+2.7 to +5.4 at 0–10 dB,
significant). The adapter was trained on raw received audio, and the enhanced audio is a different
input distribution.

## P3a — all M = 4 hydrophones (`demucs_m4`, trained on the laptop; scored on AWS)

- **Setup:** `demucs_asr`'s recipe, with dns64's first conv widened to 4 inputs (weights copied / 4)
  and 1999 train utterances. Effective batch 32 (2 × 16 accumulation), 112 epochs, `best_wer.pt` =
  epoch 98, val 23.39%; the last-10 average is 24.5%. Curves: `train_curves_demucs_m4.png`.
- **Scoring:** `baselines.py` feeds all 4 channels, float32, level-tied.

### Test WER (%) with the array baselines (all plain Whisper unless named)

| split | SNR | raw (h0) | h1 | h2 | h3 | best single (oracle) | delay-and-sum | demucs_m4 | demucs_m4 + whisper_lora_2k |
|---|---|---|---|---|---|---|---|---|---|
| test_seen | 0 | 74.0 | 82.3 | 82.2 | 71.8 | 59.1 | 61.0 | 60.9 | 56.9 |
| test_seen | 5 | 45.5 | 44.4 | 44.2 | 44.2 | 31.5 | 32.7 | 34.1 | 32.8 |
| test_seen | 10 | 24.0 | 24.1 | 23.1 | 25.1 | 15.0 | 19.3 | 18.0 | 18.0 |
| test_seen | 20 | 9.3 | 8.6 | 9.5 | 9.5 | 5.7 | 7.8 | 7.9 | 8.5 |
| test_unseen | 0 | 72.2 | 67.3 | 58.1 | 56.3 | 47.2 | 45.1 | **101.1** | **107.8** |
| test_unseen | 5 | 34.1 | 36.8 | 30.7 | 29.8 | 23.3 | 24.1 | **95.8** | **86.9** |
| test_unseen | 10 | 17.5 | 20.7 | 15.5 | 15.4 | 11.0 | 12.3 | **67.6** | **62.1** |
| test_unseen | 20 | 7.4 | 7.4 | 6.2 | 7.1 | 5.4 | 6.4 | **32.8** | **30.4** |

- **Best single hydrophone (`oracle_hydrophone.py`):** per test example, the hydrophone with the
  fewest plain-Whisper word errors (ties → lowest index).
  - **An upper bound:** it selects using the test references.
  - Picks h0/h1/h2/h3: test_seen 355/186/140/119, test_unseen 372/102/193/133 (of 800).
- **Delay-and-sum (`src/enhance.delay_and_sum`), my design choice:**
  - Each channel is shifted to h0 by the integer lag maximizing |complex cross-correlation of the
    analytic signals| (±10 ms).
  - Its carrier phase is then aligned to h0 every 250 ms (50% Hann overlap-add), and the channels
    are averaged.
  - It handles sign flips (pinned by a polarity test). No training, no test-side tuning.
  - Better than raw at all 16 points, significant at all of them (e.g. test_unseen 0 dB −27.0).
- **`demucs_m4` on test_seen:** better than raw (−13.2/−11.5/−6.0/−1.4), `demucs_asr`,
  `demucs_ft_wer` and `whisper_lora_2k` (significant at 5 and 10 dB: −3.5, −3.0).
  - **But it does not differ significantly from training-free delay-and-sum at any SNR**
    (−0.1/+1.3/−1.3/+0.1).
  - It is worse than the oracle at 5–20 dB.
- **`demucs_m4 + whisper_lora_2k`** (the cascade without retraining): on test_seen it is better
  than `whisper_lora_2k` alone (−7.3, −4.8, −3.0 at 0/5/10 dB, significant) and about equal to
  `demucs_m4`.

### Finding: `demucs_m4` fails on the held-out array (test_unseen)
- `demucs_m4` is 25–68 points *worse* than raw on test_unseen, at every SNR (significant), with
  mostly deletions and hallucinated text.
- **Diagnosis, from the inputs and weights only; no test-side tuning:**
  - In the held-out black array, adjacent hydrophones are near copies with alternating polarity. The
    mean correlation with h0 is −0.88/+0.98/−0.95.
  - In the training families correlation decays and stays mostly positive: 0.73–0.93, 0.28–0.75,
    −0.10–0.63.
  - The trained first conv still effectively averages the channels: per-channel weight cosine with
    channel 0 is 0.997, after starting from copy / 4.
  - On black the 4-channel mean keeps 15% of h0's RMS (−16.5 dB), so the speech cancels before the
    network sees it. In the training families the mean keeps 75–89%.
- This is a real generalization failure across array geometry, not a scoring bug.
- **Follow-up (user decision):** per-utterance lag + complex-phase alignment of the channels onto h0
  before `demucs_m4` (`demucs_m4_aligned`, evaluation only). **This alignment was designed after
  observing test_unseen.**

### Follow-up: channel alignment (`demucs_m4_aligned`, evaluation only, designed after seeing test_unseen)
- **Method:** per utterance, each hydrophone is shifted by the integer lag and rotated by the single
  complex phase of the peak of the analytic cross-correlation with h0 (|lag| ≤ 10 ms; the peak is
  chosen by magnitude, so a sign flip is a phase of π). Then the unchanged `demucs_m4` checkpoint
  runs. Nothing is tuned (`src/enhance.align_channels`).
- **Val (training families, n=200):** 22.8% aligned vs 23.3% unaligned, so alignment does not hurt
  where the arrays are positively correlated.

| split | SNR | raw | delay-and-sum | best single (oracle) | demucs_m4 | **demucs_m4_aligned** |
|---|---|---|---|---|---|---|
| test_seen | 0 | 74.0 | 61.0 | 59.1 | 60.9 | **53.7** |
| test_seen | 5 | 45.5 | 32.7 | 31.5 | 34.1 | **31.2** |
| test_seen | 10 | 24.0 | 19.3 | 15.0 | 18.0 | 16.4 |
| test_seen | 20 | 9.3 | 7.8 | 5.7 | 7.9 | 7.3 |
| test_unseen | 0 | 72.2 | 45.1 | 47.2 | 101.1 | **40.7** |
| test_unseen | 5 | 34.1 | 24.1 | 23.3 | 95.8 | **21.5** |
| test_unseen | 10 | 17.5 | 12.3 | 11.0 | 67.6 | **10.7** |
| test_unseen | 20 | 7.4 | 6.4 | 5.4 | 32.8 | 5.8 |

- **Alignment repairs test_unseen:** −60.4/−74.3/−57.0/−27.1 vs `demucs_m4`, all significant.
- **vs delay-and-sum:** lower at all 8 points.
  - Significant at all 4 unseen SNRs: −4.4, −2.6, −1.7, −0.6.
  - Significant at seen 0 and 10 dB: −7.3, −2.9.
- **vs raw:** significant at all 8 points.
- **vs the oracle best single hydrophone:** better at 0 dB on both sets (−5.4, −6.5); tied at 5–10 dB;
  worse at seen 20 dB (+1.7).
- **On test_seen alignment also helps** (−7.2/−2.8/−1.6 at 0/5/10 dB vs `demucs_m4`). Even the
  training arrays have inter-hydrophone phase offsets that the averaging first conv loses.

### Cascades without retraining: delay-and-sum → LoRA Whisper (evaluation only)

| split | SNR | whisper_lora_2k (raw) | demucs_m4 + lora_2k | delay-and-sum | **DAS + lora_2k** | DAS + lora_enc_2k |
|---|---|---|---|---|---|---|
| test_seen | 0 | 64.2 | 56.9 | 61.0 | **50.3** | 53.7 |
| test_seen | 5 | 37.6 | 32.8 | 32.7 | **27.1** | 27.7 |
| test_seen | 10 | 21.0 | 18.0 | 19.3 | **15.0** | 16.2 |
| test_seen | 20 | 8.7 | 8.5 | 7.8 | **7.3** | 7.9 |
| test_unseen | 0 | 53.2 | 107.8 | 45.1 | **36.7** | 37.4 |
| test_unseen | 5 | 28.2 | 86.9 | 24.1 | **18.4** | 19.3 |
| test_unseen | 10 | 15.9 | 62.1 | 12.3 | **11.1** | 11.5 |
| test_unseen | 20 | 6.7 | 30.4 | 6.4 | 6.2 | **6.1** |

- **`delay_and_sum + whisper_lora_2k`:**
  - vs `whisper_lora_2k` on raw: significant at 7 of 8 points (0 dB: seen −13.9, unseen −16.5).
  - vs `demucs_m4 + whisper_lora_2k`: significant at all 8 points (seen −6.6/−5.7/−3.0/−1.2).
  - vs delay-and-sum alone: significant at 0–10 dB seen and 0–5 dB unseen.
  - vs raw: significant at 7 of 8 points.
- **`delay_and_sum + whisper_lora_enc_2k`:** similar but slightly weaker. vs `whisper_lora_2k` on raw
  it is significant at 6 of 8 points.
- **Unlike `demucs_asr`'s output, delay-and-sum output combines well with LoRA trained on raw single
  hydrophones:** the beamformed signal stays close to the raw distribution, only cleaner.

### Best systems head to head (evaluation only; alignment caveat above applies to `demucs_m4_aligned`)

| split | SNR | whisper_lora_2k (raw) | demucs_m4_aligned | DAS + lora_2k | demucs_m4_aligned + lora_2k |
|---|---|---|---|---|---|
| test_seen | 0 | 64.2 | 53.7 | **50.3** | 53.0 |
| test_seen | 5 | 37.6 | 31.2 | **27.1** | 29.4 |
| test_seen | 10 | 21.0 | 16.4 | **15.0** | 16.3 |
| test_seen | 20 | 8.7 | 7.3 | **7.3** | 7.6 |
| test_unseen | 0 | 53.2 | 40.7 | **36.7** | 38.9 |
| test_unseen | 5 | 28.2 | 21.5 | **18.4** | 20.4 |
| test_unseen | 10 | 15.9 | **10.7** | 11.1 | 11.0 |
| test_unseen | 20 | 6.7 | 5.8 | 6.2 | **5.5** |

- **`delay_and_sum + whisper_lora_2k` − `demucs_m4_aligned`:**
  - Significant at 0 and 5 dB on both sets: seen −3.4/−4.1, unseen −4.0/−3.1.
  - Tied at 10–20 dB.
- **`demucs_m4_aligned + whisper_lora_2k`:**
  - vs `whisper_lora_2k` on raw: significant at 7 of 8 points (0 dB: −11.2 seen, −14.3 unseen).
  - vs `demucs_m4_aligned` alone: about equal; only seen 5 dB is significant (−1.8).
  - vs `delay_and_sum + whisper_lora_2k`: worse at 5 dB on both sets (+2.3, +2.0, significant).
    Seen 0 dB (+2.7) and unseen 0 dB (+2.3) are borderline, upper interval bound −0.0. Tied
    elsewhere.
- So with the adapter trained on raw h0, the training-free beamformer is a better front end than the
  trained 4-channel enhancer at low SNR.

### Cascade-trained LoRA on the aligned enhancer (`whisper_lora_cascade_m4a_2k`, AWS)
- **What ran:** the `whisper_lora_2k` recipe, unchanged:
  - encoder + decoder LoRA, r 16, α 32, dropout 0.05, q/k/v/out + fc1/fc2;
  - AdamW 5e-4, 100 warmup steps, cosine to 5e-5, batch 16, gradient checkpointing, **bf16**,
    3 epochs = 372 steps;
  - 1999 train utterances (1 align_fail excluded).
- **The only difference is the input:** `demucs_m4_aligned`'s outputs for train and val, written by
  `baselines.py --outputs data/scratch/m4a`, and its existing test outputs for scoring.
- **bf16 on the T4:** emulated, 1.6 vs 8.1 utt/s for fp16. It was kept anyway so the settings stay
  identical; the trainer has no loss scaling for fp16. Training took 1 h 13 min (tmux
  `lora_cascade_m4a`).
- **Fairness check:** with the adapter disabled, all 200 enhanced-val hypotheses are identical to
  plain Whisper (22.85%).
- **Val WER:** 21.12% at step 124, **20.37% at step 248 (`best_wer.pt`)**, 25.60% at step 372.
  Curves: `train_curves_whisper_lora_cascade_m4a_2k.png`.
- **Alignment caveat:** the alignment step in the input was designed after observing test_unseen.

| split | SNR | whisper_lora_2k (raw) | demucs_m4_aligned + lora_2k | DAS + lora_2k | **demucs_m4_aligned + cascade_m4a_2k** |
|---|---|---|---|---|---|
| test_seen | 0 | 64.2 | 53.0 | 50.3 | **48.2** |
| test_seen | 5 | 37.6 | 29.4 | **27.1** | 27.5 |
| test_seen | 10 | 21.0 | 16.3 | 15.0 | **14.0** |
| test_seen | 20 | 8.7 | 7.6 | **7.3** | 7.5 |
| test_unseen | 0 | 53.2 | 38.9 | 36.7 | **33.5** |
| test_unseen | 5 | 28.2 | 20.4 | 18.4 | **17.9** |
| test_unseen | 10 | 15.9 | 11.0 | 11.1 | **10.2** |
| test_unseen | 20 | 6.7 | 5.5 | 6.2 | **5.4** |

- **vs the same cascade without retraining** (`demucs_m4_aligned + whisper_lora_2k`): lower at all 8
  points.
  - Significant at seen 0/10 dB (−4.8, −2.3) and unseen 0/5 dB (−5.5, −2.6).
  - **Retraining the adapter on the enhancer's output pays off.**
- **vs `delay_and_sum + whisper_lora_2k`:** lower at 6 of 8 points, but significant only at
  test_unseen 0 dB (−3.2 [−5.5, −1.0]). Otherwise tied.
- **vs `whisper_lora_2k` on raw:** significant at all 8 points (0 dB: −16.0 seen, −19.7 unseen).
- **vs `demucs_m4_aligned` alone:** significant at 6 of 8 points.
- **vs raw:** significant at all 8 points (0 dB: −25.8 seen, −38.7 unseen).

### Step 3: learned array front end and the delay-and-sum adapter (laptop handoffs, scored on AWS)

Models (trained on the laptop; on AWS only scored, following each README):
- **`whisper_lora_array_2k`**: Whisper small.en with an encoder LoRA and a small learned front end
  (110,736 parameters) that takes **all 4 hydrophones of `_rx`**, attends across them per frame, and adds
  a zero-initialized residual to hydrophone 0's log-mel. The log-mel is polarity-invariant, so the
  black array's sign flips do not matter here. Original 2000 utterances, seed 230.
- **`delay_and_sum + whisper_lora_enc_das_2k`**: an encoder-only LoRA trained on the delay-and-sum output,
  scored on the delay-and-sum test outputs.
- **`whisper_lora_array_2k_h0copy`**: the same array model with hydrophone 0 copied into all 4 inputs
  (control, evaluation only).

Val checks: array_2k 25.33% (laptop 25.25%); enc_das_2k 20.80% (laptop 20.77%). Both are within 0.5.

| split | SNR | enc_2k (h0) | array_2k | array_2k h0copy | DAS + enc_2k | DAS + enc_das_2k | m4_aligned + cascade_m4a_2k |
|---|---|---|---|---|---|---|---|
| test_seen | 0 | 64.5 | 57.8 | 66.5 | 53.7 | 49.4 | **48.2** |
| test_seen | 5 | 36.9 | 32.3 | 38.8 | 27.7 | 28.8 | **27.5** |
| test_seen | 10 | 21.5 | 18.1 | 21.6 | 16.2 | 15.7 | **14.0** |
| test_seen | 20 | 8.9 | 8.2 | 8.9 | 7.9 | **7.5** | **7.5** |
| test_unseen | 0 | 51.8 | 46.7 | 53.3 | 37.4 | 38.0 | **33.5** |
| test_unseen | 5 | 28.9 | 25.9 | 29.3 | 19.3 | 19.9 | **17.9** |
| test_unseen | 10 | 16.0 | 14.1 | 16.3 | 11.5 | 10.4 | **10.2** |
| test_unseen | 20 | 7.1 | 6.7 | 6.8 | 6.1 | 5.8 | **5.4** |

Paired differences (points, 95% CI; * = CI excludes 0):
- **Key comparison, `array_2k` − `DAS + enc_das_2k`:** +8.4* / +3.5* / +2.4* / +0.6 (seen, 0/5/10/20 dB);
  +8.7* / +6.0* / +3.7* / +0.9* (unseen).
  - **The learned array front end is clearly worse than classical delay-and-sum feeding an adapter.**
  - It is significant at 7 of 8 points.
- **`array_2k` − `enc_2k`:** −6.7* / −4.7* / −3.4* / −0.7* seen; −5.1* / −3.0* / −1.9* / −0.4 unseen.
  - The extra hydrophones help over a mono adapter.
- **`array_2k` − `array_2k_h0copy`:** −8.7* / −6.5* / −3.5* / −0.7* seen; −6.7* / −3.4* / −2.2* / −0.1 unseen.
  - With h0 copied into every input, the model is worse than the mono enc_2k adapter.
  - So the gain comes from the other hydrophones, not from the added parameters.
- **`array_2k` − `demucs_m4`:** about 0 on seen; −54 to −70* on unseen.
  - The log-mel front end does not suffer the polarity failure.
- **`array_2k` − `demucs_m4_aligned`:** +4.1* / +1.0 / +1.7 / +0.9 seen; +6.0* / +4.4* / +3.4* / +0.9* unseen.
- **`array_2k` − `best_single_hydrophone`:** −1.4 / +0.8 / +3.1* / +2.5* seen; −0.5 / +2.6* / +3.1* / +1.4* unseen.
  - The oracle is optimistically biased; see the caveat in P3a.
- **`DAS + enc_das_2k` − `DAS + enc_2k`** (the same input, an adapter trained on delay-and-sum vs on raw h0):
  - −4.3 / +1.1 / −0.6 / −0.4 seen; +0.6 / +0.7 / −1.1* / −0.2 unseen.
  - Training the adapter on delay-and-sum gives essentially nothing over the raw-trained adapter.
  - The seen 0 dB CI is very wide ([−16.0, +2.5]), because a few long hallucinated hypotheses of
    `DAS + enc_2k` dominate that cell.
- **`DAS + enc_das_2k` − `enc_2k`:** significant at all 8 points (0 dB: −15.1 seen, −13.8 unseen).

**KEY comparison (overnight 2a), `demucs_m4_aligned + whisper_lora_cascade_m4a_2k` − `delay_and_sum + whisper_lora_enc_das_2k`**, seed 230:

| split | 0 dB | 5 dB | 10 dB | 20 dB |
|---|---|---|---|---|
| test_seen | −1.1 [−3.4, +1.2] | −1.3 [−2.9, +0.3] | **−1.7 [−2.9, −0.4]** | +0.0 [−0.7, +0.8] |
| test_unseen | **−4.5 [−6.5, −2.5]** | **−2.1 [−3.6, −0.6]** | −0.2 [−1.2, +0.8] | −0.5 [−1.2, +0.2] |

- The learned enhancer cascade wins significantly at 3 of 8 points, mostly at low SNR on the held-out
  family, and is never significantly worse.
- **Confounds:**
  - Adapter type: cascade_m4a_2k is an **encoder + decoder** LoRA, and enc_das_2k is **encoder-only**.
    The matched comparison is `whisper_lora_das_2k` (encoder + decoder on delay-and-sum), when it arrives.
  - The m4_aligned alignment was designed after seeing test_unseen.
  - Single seed on both sides; the cascade seeds will follow.

## Overnight queue (2026-12-04, AWS): log, deviations, rulings

User decisions: step B and P2b are skipped, the GPU is used for scoring, and the instance is not touched.
Later change from the user: `whisper_lora_cbf_2k` (a learned complex beamformer over the 4 aligned
hydrophones + encoder LoRA) may replace `whisper_lora_enc_das_v2` as item 2f.
- **Seed-repeat method names:** the READMEs ask for "method names = folder names". The enc_das seeds are
  named `delay_and_sum+whisper_lora_enc_das_2k_s2` / `_s3`, consistent with the original's
  `delay_and_sum+whisper_lora_enc_das_2k`. The audio-from prefix shows the input.
- **`raw` val outputs** did not exist on AWS, so the first `enc_2k_s2` val check failed with a missing file.
  They were generated with `baselines.py --method raw --splits val` (h0 copy, no processing). The enc_2k
  seeds were then rescored in a follow-up job.
- **Two scoring jobs share the GPU:** one job kept the T4 only about 40% busy. `update_results` now holds an
  exclusive file lock. A 4-process test reproduced the lost-update race without the lock. The first seed
  job had started with the old code; at the end, `results.csv` is checked for every expected
  method × split.
- **New evaluator input modes** (TDD, `tests/test_evaluate.py`), per the array_das / dasanchor READMEs:
  - `rx_das`: the 4 hydrophones plus the delay_and_sum output as channel 5, int16 / 32768; length
    mismatch raises.
  - Controls: `rx_das_dascopy` (x[:,4] = h0), `rx_das_h0copy` (h0 into all 5) and `rx_das_das123`
    (x[:,1:4] = delay_and_sum).
  - Recognizer `<key>_feoff`: the same checkpoint with its front end dropped, used on mono audio.
  - The transcript-cache hash covers both files.
- **Tables:** `scripts/report_tables.py` writes `final_table.csv` / `.md`. Multi-seed models are shown as
  mean ± SD; the CI columns are the original seed's.

## Overnight queue (2026-12-04, laptop): log, deviations, rulings

The laptop trains and hands off; AWS scores. No test set was read on the laptop. Every model below gets a
fairness check, a reload check, val controls, val WER (best and mean of the 3 evaluations), and a hash-checked
README handoff. Queue scripts: `scripts/run_dasanchor.sh`, `run_overnight_a.sh` / `_b.sh` / `_c.sh`. GPU failures
resume from `latest.pt` at the last epoch boundary (`overnight_lib.sh: train_retry`), and no run starts after 06:45 PT.

### Design calls made before the runs (array_v2, cbf)
- **Shared normalization (array_v2), premise corrected:** Whisper's log-mel is absolute log10 power. The only
  per-utterance step is the floor at max − 8, so separately computed log-mels already keep relative levels.
  Implemented as specified: one common floor, the delay-and-sum anchor's. The anchor stays exactly Whisper's.
  On real val examples the shared floor changes about 20% of each hydrophone's bins (`tests/test_array_frontend.py`).
- **array_v2 gate learning rate:** the gate is one scalar initialized to 0. Adam moves a parameter about lr per step,
  so at the front end's 1e-4 the gate could reach at most about 0.04 in 372 steps. It therefore has its own
  parameter group, lr 1e-2, on the same schedule, with no weight decay (`array_frontend.gate_lr`).
- **Item 6 replaced:** at the user's request (00:55), whisper_lora_cbf_2k replaces whisper_lora_enc_das_v2. The
  delay-and-sum job on processed_v2 train was stopped at 5800/7138; its partial outputs stay in scratch, unused.
- **cbf inputs:** `scripts/align_rx.py` writes per-utterance aligned 4-channel FLACs with demucs_m4_aligned's exact
  `align_channels` call, to `data/scratch/aligned4`. 4 samples clipped in train and 0 in val. AWS needs the same
  script on the test sets.

### Item 1: whisper_lora_array_dasanchor_2k seeds 231 / 232 (handed off 01:15)
| model (val WER, all 200) | best: mean ± SD over seeds 230/231/232 | mean of evaluations |
|---|---|---|
| whisper_lora_array_dasanchor_2k | 20.89 ± 0.26 (20.61 / 20.93 / 21.12) | 22.04 ± 0.50 |
| delay_and_sum → whisper_lora_enc_das_2k | 21.18 ± 0.37 (20.77 / 21.26 / 21.50) | 22.22 ± 0.83 |

- The 0.29-point gap is within the seed spread.
- On every seed, replacing h1–h3 with delay-and-sum copies changes val WER by ≤ 0.14 points, so the hydrophones are not used.
- Turning the front end off costs 1.2 / 6.3 / 0.3 points, depending on how much each seed's adapter relies on the front end's correction.
- Neither seed run was interrupted, and both reloads reproduced exactly.

### Item 2: whisper_lora_cascade_m4a_2k seeds 231 / 232 (handed off 01:55)
| model (val WER, all 200) | best: mean ± SD over seeds 230/231/232 | mean of evaluations |
|---|---|---|
| demucs_m4_aligned → whisper_lora_cascade_m4a_2k (enc + dec LoRA) | 20.43 ± 0.11 (20.37 AWS / 20.56 / 20.37) | 21.28 ± 0.94 |
| delay_and_sum → whisper_lora_enc_das_2k (enc LoRA) | 21.18 ± 0.37 | 22.22 ± 0.83 |

- Seed 230 was trained on the AWS T4 and seeds 231/232 on the laptop. Train losses agree within 0.01, and the laptop
  fairness check reproduces AWS's 22.849% exactly, so there is no sign of a hardware effect. AWS seed 230's 25.60% at
  step 372 does not recur on the laptop seeds (20.99 / 20.80).
- The cascade leads seed by seed by 0.4–1.1 points on val, but its adapter type differs (encoder + decoder). Item 3 removes that difference.
- Both reloads reproduced exactly.

### Item 3: whisper_lora_das_2k (delay-and-sum → encoder + decoder LoRA; handed off 02:15)
One change from whisper_lora_enc_das_2k: encoder + decoder LoRA (whisper_lora_2k's recipe), seed 230.

| val WER (all 200), seed 230 | evaluations 124 / 248 / 372 | best |
|---|---|---|
| delay_and_sum → whisper_lora_das_2k (enc + dec) | 22.61 / 22.07 / 27.06 | 22.07 |
| delay_and_sum → whisper_lora_enc_das_2k (enc) | 27.49 / 20.77 / 21.23 | 20.77 |
| demucs_m4_aligned → whisper_lora_cascade_m4a_2k (enc + dec) | 21.12 / 20.37 / 25.60 | 20.37 |

- With the same adapter type, the aligned-Demucs cascade is 1.7 points better than the delay-and-sum one.
- On delay-and-sum input the encoder-only adapter is better. The encoder + decoder adapter overfits in epoch 3
  (train loss 0.187 against 0.342), with the same step-372 jump as AWS's cascade seed 230.
- Fairness was exact and the reload reproduced exactly.

### Item 4: whisper_lora_array_v2_2k (handed off 02:50)
dasanchor + three front-end changes: shared normalization, ±5-frame Conv1d context, and gated softmax selection
(gate initialized to 0, own lr 1e-2). Seed 230.

| val WER (all 200) | evaluations 124 / 248 / 372 | best | h1–h3 → das copies | front end off |
|---|---|---|---|---|
| whisper_lora_array_v2_2k | 22.01 / 20.26 / 19.88 | **19.88** | 21.20 (+1.32) | 21.66 |
| whisper_lora_array_dasanchor_2k (s230) | 25.17 / 20.61 / 20.88 | 20.61 | 20.74 (+0.13) | 21.85 |

- **Gate:** 0.73 after training. In the pilot it reached 0.19 by step 31, while the selection weights stayed at 0.200 ± 0.001.
- **Selection weights** (all val, h0..h3, das): 0.226 / 0.196 / 0.199 / 0.219 / 0.160. They vary little with SNR (full table in the README).
- **v2 uses the hydrophones, and dasanchor does not.** Single-hydrophone replacements cost little or help (h1 → 19.29, h2 → 19.50, h3 → 20.53),
  so the use is joint.
- Shared normalization: Whisper's log-mel is absolute, so only the floor changes (see the design calls above).

### Item 5: fusion branch → `whisper_lora_fusion_2k` (dasanchor's design + Demucs token)
The user's rule: the improved design "works" only if (i) array_v2's best val WER ≤ 20.61 − 1.0, and (ii) h1–h3 → das copies raise it by ≥ 0.8.
- (i) **fails:** 19.88 is 0.73 better, not 1.0.
- (ii) **holds:** +1.32.
- So the improved design was not applied to fusion. Decided automatically by `run_overnight_b.sh` (`logs/fusion_branch.json`).

### Item 6 (replacement): whisper_lora_cbf_2k, a learned complex beamformer (handed off 03:40)
Aligned 4 hydrophones → Whisper STFT → per-frame Transformer over 4 tokens (log-magnitude, cos/sin of the phase vs h0) → complex weights
(1/4 at init) → Σ w_c X_c → Whisper's log-mel → encoder LoRA (enc_das_2k's recipe). Seed 230.

| val WER (all 200) | best | notes |
|---|---|---|
| mean of aligned channels → plain small.en (= init) | 23.87 | delay_and_sum → plain: 25.36 |
| **whisper_lora_cbf_2k** | **20.74** | evaluations 21.96 / 20.74 / 24.60 |
| weights frozen at 1/4, same adapter | 20.58 | learned weights add nothing |
| h0 copied into all 4 | 28.57 | |
| delay_and_sum → whisper_lora_enc_das_2k (s230) | 20.77 | |

- Fairness (the user's "close, not exact"): the init log-mel equals Whisper's on the mean of the aligned channels within 2.4e-5.
  The adapter disabled and a fresh adapter give identical hypotheses. The init model is 1.48 points *better* than delay_and_sum → plain.
- Reload exact; the weights moved only slightly from 1/4 (mean |Δ| 0.02–0.05).
- AWS must run `scripts/align_rx.py` on the test sets (README).

### Queue end
Every item finished by 03:40 PT: no GPU errors, no resumes, and nothing started near the 06:45 cutoff. whisper_lora_enc_das_v2 (the original item 6) was
not run, because the user replaced it. No training ran after 03:40.

## Overnight test results (2026-12-04, AWS): every handoff scored on test_seen and test_unseen

### Seed repeats: `enc_2k`, `array_2k`, `enc_das_2k` (overnight 1; 3 seeds each)

Seeds 230 (original), 231 (`_s2`) and 232 (`_s3`), trained on the laptop. Every val check is within 0.5 points of the laptop README:
- enc_2k: 27.73 / 27.68;
- array_2k: 25.36 / 24.49;
- enc_das: 21.15 / 21.55.

Test WER (%), mean ± SD over 3 seeds:

| split | SNR | enc_2k (h0) | array_2k | array_2k h0copy | DAS + enc_das_2k |
|---|---|---|---|---|---|
| test_seen | 0 | 65.1 ± 0.6 | 56.8 ± 1.0 | 68.0 ± 4.4 | **50.6 ± 1.8** |
| test_seen | 5 | 37.6 ± 0.7 | 32.0 ± 0.5 | 38.2 ± 0.5 | **28.5 ± 0.3** |
| test_seen | 10 | 21.3 ± 0.3 | 17.9 ± 0.2 | 21.6 ± 0.3 | **15.7 ± 0.2** |
| test_seen | 20 | 8.8 ± 0.3 | 8.3 ± 0.2 | 9.0 ± 0.1 | **7.7 ± 0.4** |
| test_unseen | 0 | 53.4 ± 2.4 | 46.5 ± 1.1 | 53.7 ± 0.8 | **38.0 ± 0.3** |
| test_unseen | 5 | 29.2 ± 0.8 | 26.2 ± 0.3 | 29.4 ± 0.4 | **19.8 ± 0.7** |
| test_unseen | 10 | 15.7 ± 0.3 | 14.2 ± 0.2 | 16.1 ± 0.2 | **10.7 ± 0.6** |
| test_unseen | 20 | 7.1 ± 0.1 | 6.9 ± 0.1 | 7.0 ± 0.2 | **5.7 ± 0.1** |

Seed-by-seed paired comparisons (count of the 8 points with a CI excluding 0, per seed 230 / 231 / 232):
- **`array_2k` − `DAS + enc_das_2k`:** worse at 7 / 7 / 7 of 8 points, never better.
  - Per-seed differences at unseen 0 dB: +8.7, +9.7, +7.0.
  - **The key step-3 conclusion is seed-robust:** a learned attention combiner of the 4 log-mels is clearly
    worse than classical delay-and-sum feeding an adapter.
- **`array_2k` − `enc_2k`:** better at 7 / 6 / 7 of 8 points (unseen 0 dB: −5.1, −8.8, −7.1).
- **`DAS + enc_das_2k` − `enc_2k`:** better at 8 / 7 / 8 of 8 points (unseen 0 dB: −13.8, −18.4, −14.1).
- **`array_2k` − `array_2k_h0copy`:** better at 7 / 7 / 7 of 8 points.
  - On every seed, the array model's gain comes from the other hydrophones, not from its added parameters.
- Seed SDs are mostly 0.2–1.0 points. They are larger at 0 dB, where a few long hallucinated hypotheses move
  corpus WER (h0copy seen 0 dB: ± 4.4; enc_2k unseen 0 dB: ± 2.4).

### `whisper_lora_array_das_2k` (overnight 1; laptop handoff, scored on AWS)

The `array_2k` front end with a 5th token: the delay-and-sum log-mel. The residual is still added to
**hydrophone 0's** log-mel. Input mode `rx_das`. Val 24.25% here (laptop 24.25%). Single seed (230).

| split | SNR | array_2k | **array_das_2k** | dascopy control | h0copy control | DAS + enc_das_2k |
|---|---|---|---|---|---|---|
| test_seen | 0 | 57.8 | 55.6 | 58.2 | 66.3 | **49.4** |
| test_seen | 5 | 32.3 | 33.6 | 34.1 | 39.6 | **28.8** |
| test_seen | 10 | 18.1 | 18.1 | 19.4 | 22.0 | **15.7** |
| test_seen | 20 | 8.2 | 8.7 | 8.7 | 9.2 | **7.5** |
| test_unseen | 0 | 46.7 | 46.5 | 47.4 | 58.5 | **38.0** |
| test_unseen | 5 | 25.9 | 26.3 | 27.0 | 30.0 | **19.9** |
| test_unseen | 10 | 14.1 | 14.3 | 14.7 | 16.5 | **10.4** |
| test_unseen | 20 | 6.7 | 7.0 | 7.1 | 7.3 | **5.8** |

Controls:
- **dascopy:** the delay-and-sum token is replaced by h0.
- **h0copy:** h0 is copied into all 5 inputs.

Paired differences (array_das_2k − other; * = 95% CI excludes 0):
- **vs `DAS + enc_das_2k`:** significantly worse at all 8 points.
  - 0 dB: +6.2* (seen) and +8.5* (unseen).
  - 20 dB: +1.1* and +1.2*.
- **vs `array_2k`:** no significant difference at any point (−2.2 to +1.3).
  - **The extra delay-and-sum token does not help** while the residual stays anchored on h0.
- **vs dascopy:** −2.7* / −0.6 / −1.3* / −0.1 (seen); −0.9 / −0.7 / −0.4 / −0.1 (unseen).
  - The model uses the delay-and-sum token a little.
- **vs h0copy:** significant at 7 of 8 points (0 dB: −10.7* seen, −12.0* unseen).
  - It does use the other inputs.

The laptop's diagnosis is consistent with this: a small residual on h0's log-mel can only nudge h0
toward the delay-and-sum features. The dasanchor variant (residual on the delay-and-sum log-mel) tests that.

### KEY comparison over 3 seeds (overnight 2a): `demucs_m4_aligned → whisper_lora_cascade_m4a_2k` vs `delay_and_sum → whisper_lora_enc_das_2k`

Seeds 230 (original; cascade trained on AWS), 231 (`_s2`) and 232 (`_s3`); the cascade seeds 231/232 were trained on the laptop.
Val checks: cascade 20.53 / 20.37 (laptop 20.56 / 20.37); enc_das 21.15 / 21.55 (laptop 21.26 / 21.50).

| split | SNR | cascade_m4a: mean ± SD | DAS + enc_das: mean ± SD | cascade − DAS: mean (per seed 230, 231, 232) |
|---|---|---|---|---|
| test_seen | 0 | 48.4 ± 0.5 | 50.6 ± 1.8 | −2.2 (−1.1, −0.7, **−4.7**) |
| test_seen | 5 | 26.9 ± 0.6 | 28.5 ± 0.3 | −1.6 (−1.3, −1.5, −2.0) |
| test_seen | 10 | 14.6 ± 0.6 | 15.7 ± 0.2 | −1.0 (**−1.7**, −0.6, −0.9) |
| test_seen | 20 | 7.8 ± 0.2 | 7.7 ± 0.4 | +0.0 (+0.0, −0.1, +0.2) |
| test_unseen | 0 | 33.4 ± 0.5 | 38.0 ± 0.3 | **−4.6** (**−4.5, −3.9, −5.5**) |
| test_unseen | 5 | 17.7 ± 0.2 | 19.8 ± 0.7 | **−2.1** (**−2.1, −2.7, −1.6**) |
| test_unseen | 10 | 9.7 ± 0.4 | 10.7 ± 0.6 | −1.0 (−0.2, **−1.8**, −0.9) |
| test_unseen | 20 | 5.4 ± 0.1 | 5.7 ± 0.1 | −0.3 (−0.5, −0.1, −0.3) |

Bold per-seed values: the paired 95% CI excludes 0 for that seed. SD is over the three seeds.
- **The cascade's advantage on the held-out family at 0 and 5 dB holds on every seed** (each seed significant).
  The 3-seed mean differences are −4.6 and −2.1 points. They are 9 and 3 times the larger seed SD.
- test_seen: lower on average at 0/5/10 dB (−2.2, −1.6, −1.0). Per seed this is significant only at 2 of 12 points.
  There is no difference at 20 dB.
- **The cascade is never significantly worse,** at any seed and any point.
- **Caveats:**
  - Adapter type: encoder + decoder (cascade) vs encoder-only (enc_das). The matched single-seed comparison
    (`DAS + whisper_lora_das_2k`, above) gives the same pattern (unseen 0 dB −3.2*).
  - The `demucs_m4_aligned` alignment was designed after seeing test_unseen.

### Matched adapter types: `delay_and_sum + whisper_lora_das_2k` (overnight 2b)

`whisper_lora_das_2k` is `whisper_lora_enc_das_2k` with an **encoder + decoder** LoRA, the same adapter type as
`whisper_lora_cascade_m4a_2k`. It was trained on the laptop on the delay-and-sum outputs (seed 230); the val check is 22.07% (laptop 22.07%).

| split | SNR | DAS + enc_das_2k (enc) | **DAS + das_2k (enc+dec)** | m4_aligned + cascade_m4a_2k (enc+dec) |
|---|---|---|---|---|
| test_seen | 0 | 49.4 | 49.8 | **48.2** |
| test_seen | 5 | 28.8 | 28.3 | **27.5** |
| test_seen | 10 | 15.7 | 15.4 | **14.0** |
| test_seen | 20 | 7.5 | **7.3** | 7.5 |
| test_unseen | 0 | 38.0 | 36.7 | **33.5** |
| test_unseen | 5 | 19.9 | 19.2 | **17.9** |
| test_unseen | 10 | 10.4 | 10.8 | **10.2** |
| test_unseen | 20 | 5.8 | 5.5 | **5.4** |

- **Matched key comparison, `cascade_m4a` − `DAS + das_2k`:**
  - test_seen: −1.5 / −0.9 / **−1.3*** / +0.2.
  - test_unseen: **−3.2*** / **−1.4*** / −0.6 / −0.2.
  - With the same adapter type, the aligned learned enhancer still wins significantly at 3 of 8 points
    (seen 10 dB, unseen 0 and 5 dB) and is never significantly worse.
  - The unseen 0 dB gap shrinks from −4.5 (vs encoder-only) to −3.2.
- **Adapter type alone, `das_2k` − `enc_das_2k`** (same delay-and-sum input): −1.3 to +0.4, none significant.
  - On test, encoder + decoder vs encoder-only makes no difference. On val, encoder-only was 1.3 points better (20.77 vs 22.07).
- **vs raw:** significant at all 8 points (0 dB: −24.3 seen, −35.5 unseen).
- Caveats:
  - Single seed for das_2k.
  - The alignment in `demucs_m4_aligned` was designed after seeing test_unseen.

whisper_lora_fusion_2k (handed off 03:15): dasanchor + demucs_m4_aligned as a 6th source, seed 230.

| val WER (all 200) | evaluations 124 / 248 / 372 | best | Demucs → das | h1–h3 → das |
|---|---|---|---|---|
| whisper_lora_fusion_2k | 22.34 / 20.69 / 21.26 | **20.69** | 22.28 (+1.59) | 20.80 (+0.11) |
| whisper_lora_array_dasanchor_2k (s230) | 25.17 / 20.61 / 20.88 | 20.61 | – | 20.74 |
| demucs_m4_aligned → cascade_m4a_2k (s230) | 21.12 / 20.37 / 25.60 | 20.37 | – | – |

- The Demucs token is used (removing it costs 1.6 points), but adding it gives no gain over dasanchor.
- It is also no better than the plain aligned-Demucs cascade, whose adapter differs (encoder + decoder).
- Fairness was exact, and the reload reproduced exactly.
- The README gives AWS the exact 6-channel input: h0–h3, delay_and_sum, demucs_m4_aligned.

### `whisper_lora_array_dasanchor_2k`, seed 230 (overnight 2c; laptop handoff, scored on AWS)

The array_das design, but with the front end's residual added to the **delay-and-sum** log-mel (anchor = input 4).
At initialization the model is exactly delay_and_sum → plain small.en. Val 20.69% (laptop 20.61%).
The `_feoff` control first crashed with a KeyError; it was rerun after a fix, val 21.80% (laptop 21.85%).

| split | SNR | array_das_2k (anchor h0) | **dasanchor** | das123 control | feoff control | DAS + enc_das_2k | m4_aligned + cascade_m4a_2k |
|---|---|---|---|---|---|---|---|
| test_seen | 0 | 55.6 | 50.6 | 50.4 | 53.0 | 49.4 | **48.2** |
| test_seen | 5 | 33.6 | 28.3 | 28.2 | 27.8 | 28.8 | **27.5** |
| test_seen | 10 | 18.1 | 15.1 | 15.4 | 15.7 | 15.7 | **14.0** |
| test_seen | 20 | 8.7 | 8.4 | 8.4 | 7.7 | **7.5** | **7.5** |
| test_unseen | 0 | 46.5 | 37.1 | 37.1 | 38.1 | 38.0 | **33.5** |
| test_unseen | 5 | 26.3 | 19.7 | 19.9 | 20.0 | 19.9 | **17.9** |
| test_unseen | 10 | 14.3 | 10.8 | 10.8 | 10.7 | 10.4 | **10.2** |
| test_unseen | 20 | 7.0 | 5.7 | 5.8 | 5.7 | 5.8 | **5.4** |

Controls:
- **das123:** hydrophones 1–3 are replaced by copies of delay-and-sum.
- **feoff:** the front end is turned off; the trained adapter runs on mono delay-and-sum.

Paired differences (dasanchor − other; * = CI excludes 0):
- **vs `DAS + enc_das_2k` (key bar):** −0.9 to +1.2, none significant.
  - **Tied:** the learned array front end anchored on delay-and-sum performs like delay-and-sum feeding an
    adapter trained on it.
- **vs `array_das_2k` (anchor h0):** significant at 7 of 8 points (0 dB: −5.0 seen, −9.4 unseen).
  - **Moving the anchor is what matters.**
- **vs das123:** |Δ| ≤ 0.2 everywhere, none significant.
  - **The individual hydrophones are not used**, which confirms the laptop's val finding on test.
- **vs feoff:** significant only at unseen 0 dB (−1.0*). Otherwise −2.4 to +0.7, not significant.
- **vs `cascade_m4a`:** the cascade is better at all 8 points, significantly at unseen 0 dB (+3.6*) and 5 dB (+1.8*).

### `whisper_lora_array_dasanchor_2k` over 3 seeds (overnight 2c)

Seeds 230 / 231 / 232. Val checks:
- the model: 20.69 / 20.99 / 21.07 (laptop 20.61 / 20.93 / 21.12);
- feoff: 21.80 / 27.19 / 21.37 (laptop 21.85 / 27.19 / 21.45).

| split | SNR | dasanchor | das123 control | feoff control | DAS + enc_das_2k | dasanchor − DAS, per seed |
|---|---|---|---|---|---|---|
| test_seen | 0 | 50.1 ± 1.8 | 49.5 ± 1.1 | 51.8 ± 2.8 | 50.6 ± 1.8 | +1.2, +1.9, −4.6* |
| test_seen | 5 | 27.9 ± 0.4 | 28.5 ± 0.2 | 28.8 ± 1.5 | 28.5 ± 0.3 | −0.5, −0.7, −0.5 |
| test_seen | 10 | 15.4 ± 0.5 | 15.5 ± 0.4 | 15.8 ± 0.3 | 15.7 ± 0.2 | −0.6, +0.1, −0.3 |
| test_seen | 20 | 8.1 ± 0.3 | 8.2 ± 0.2 | 8.0 ± 0.3 | 7.7 ± 0.4 | +0.9, −0.1, +0.3 |
| test_unseen | 0 | 37.0 ± 0.1 | 37.2 ± 0.3 | 37.4 ± 0.6 | 38.0 ± 0.3 | −0.9, −0.9, −1.3 |
| test_unseen | 5 | 19.6 ± 0.2 | 19.7 ± 0.1 | 20.0 ± 0.6 | 19.8 ± 0.7 | −0.3, −0.7, +0.4 |
| test_unseen | 10 | 11.1 ± 0.3 | 11.0 ± 0.3 | 11.0 ± 0.4 | 10.7 ± 0.6 | +0.4, +0.0, +0.7* |
| test_unseen | 20 | 5.8 ± 0.1 | 5.8 ± 0.0 | 5.7 ± 0.0 | 5.7 ± 0.1 | −0.1, +0.1, +0.1 |

Cells are mean ± SD over 3 seeds. The last column is the seed-by-seed paired difference (seed k vs `enc_das_2k` seed k).
- **dasanchor ties `DAS + enc_das_2k` on all three seeds.**
  - Two of 24 seed × point differences are significant, one in each direction.
  - The 3-seed means differ by ≤ 1.0 point everywhere.
- **The hydrophones are unused on every seed.** das123 is within 0.6 points of the model everywhere.
- **The front end's correction does little on test.**
  - feoff costs ≤ 2.9 points, and only 1 of 24 seed × point differences is significant.
  - On val, seed 231's feoff cost 6.3 points (27.19 vs 20.93). On test the same seed loses at most 2.1, none significant.
    The large val effect does not carry over.

### `whisper_lora_array_v2_2k` (overnight 2d; laptop handoff, scored on AWS)

The dasanchor design plus the user's three front-end changes:
- shared normalization;
- ±5-frame Conv1d context;
- gated per-frame softmax selection over the 5 sources (the gate opened to 0.73 in training).

Input `rx_das`, seed 230. Val checks:
- the model: 19.88% (laptop 19.88%);
- feoff: 21.66% (laptop 21.66%);
- das123: 21.20% (laptop 21.20%).

Method name `whisper_lora_array_v2_2k`; the README suggested `delay_and_sum+whisper_lora_array_v2_2k`, renamed for consistency with dasanchor.

| split | SNR | dasanchor | **array_v2** | das123 control | feoff control | DAS + enc_das_2k | m4_aligned + cascade_m4a_2k |
|---|---|---|---|---|---|---|---|
| test_seen | 0 | 50.6 | **44.4** | 52.5 | 51.3 | 49.4 | 48.2 |
| test_seen | 5 | 28.3 | **24.7** | 28.0 | 29.7 | 28.8 | 27.5 |
| test_seen | 10 | 15.1 | **13.1** | 15.9 | 16.4 | 15.7 | 14.0 |
| test_seen | 20 | 8.4 | 8.3 | 7.7 | 8.0 | **7.5** | **7.5** |
| test_unseen | 0 | 37.1 | 36.7 | 37.5 | 37.0 | 38.0 | **33.5** |
| test_unseen | 5 | 19.7 | 19.6 | 20.2 | 19.8 | 19.9 | **17.9** |
| test_unseen | 10 | 10.8 | 11.2 | 11.3 | 11.2 | 10.4 | **10.2** |
| test_unseen | 20 | 5.7 | 5.4 | 5.5 | **5.3** | 5.8 | 5.4 |

Paired differences (array_v2 − other; * = CI excludes 0):

| vs | seen 0 | seen 5 | seen 10 | seen 20 | unseen 0 | unseen 5 | unseen 10 | unseen 20 |
|---|---|---|---|---|---|---|---|---|
| dasanchor | −6.2* | −3.6* | −2.0* | −0.1 | −0.4 | −0.1 | +0.3 | −0.3 |
| DAS + enc_das_2k | −5.0* | −4.1* | −2.6* | +0.8 | −1.3 | −0.3 | +0.8* | −0.4 |
| das123 control | −8.1* | −3.3* | −2.8* | +0.6 | −0.8 | −0.6 | −0.1 | −0.1 |
| feoff control | −7.0* | −4.9* | −3.3* | +0.3 | −0.4 | −0.2 | +0.0 | +0.1 |
| m4_aligned + cascade_m4a_2k | −3.9* | −2.7* | −0.9 | +0.8 | **+3.2*** | **+1.7*** | +1.0 | +0.1 |

- **On the training families (test_seen), array_v2 is the best system scored so far** at 0/5/10 dB: 44.4 / 24.7 / 13.1.
  - It beats dasanchor, `DAS + enc_das_2k` and the m4_aligned cascade significantly at 0 and 5 dB.
- **On the held-out family (test_unseen) the gain disappears.**
  - It is tied with dasanchor and `DAS + enc_das_2k`, and its controls change nothing.
  - It is significantly worse than the m4_aligned cascade at 0 and 5 dB.
- **The controls explain the split:**
  - On test_seen, removing the hydrophones (das123) costs up to 8.1 points and turning the front end off costs up to 7.0.
  - On test_unseen, both cost ≤ 0.8 and are not significant.
  - **The learned hydrophone selection works on the arrays it was trained on and does not transfer to the held-out array.**
    The model then falls back to delay-and-sum + adapter behaviour.
  - This fits the earlier finding that the black array differs (alternating polarity, a different geometry).
    The log-mel inputs are polarity-invariant, so the cause is more likely the geometry or the channel statistics. This was not tested.
- Single seed. The val gain over dasanchor was 0.73, below the user's 1.0-point fusion bar, so fusion used the dasanchor branch.

### Fusion: `whisper_lora_fusion_2k` (overnight 2e; laptop handoff, scored on AWS)

**Branch:** the laptop took the **dasanchor** branch (`fusion_branch.json`).
- The user's rule needs array_v2 ≥ 1.0 point better than dasanchor on val, and its das123 control costing ≥ 0.8 points.
- array_v2 was 0.73 better, so the first condition failed.

The model is dasanchor's design plus a 6th source, the `demucs_m4_aligned` output, with the residual anchored on delay-and-sum.
- New evaluator input mode `rx_das_m4a`: 4 rx + delay_and_sum + demucs_m4_aligned, int16 / 32768, in the README's order.
- Controls: `_demucs2das`, `_das123`, `_feoff`.
- Val checks:
  - the model: 20.77% (laptop 20.69%);
  - demucs2das: 22.28% (22.28%);
  - das123: 20.83% (20.80%);
  - feoff: 21.47% (21.50%).
- Seed 230.

| split | SNR | dasanchor | **fusion** | demucs2das | das123 | feoff | DAS + das_2k (enc+dec) | m4_aligned + cascade_m4a_2k |
|---|---|---|---|---|---|---|---|---|
| test_seen | 0 | 50.6 | 48.6 | 50.0 | 48.5 | 51.6 | 49.8 | **48.2** |
| test_seen | 5 | 28.3 | **26.8** | 28.9 | **26.8** | 29.0 | 28.3 | 27.5 |
| test_seen | 10 | 15.1 | 15.5 | 15.7 | 15.1 | 15.9 | 15.4 | **14.0** |
| test_seen | 20 | 8.4 | **7.2** | **7.2** | 7.3 | 7.5 | 7.3 | 7.5 |
| test_unseen | 0 | 37.1 | 36.5 | 39.0 | 36.9 | 39.6 | 36.7 | **33.5** |
| test_unseen | 5 | 19.7 | 19.0 | 20.4 | 18.9 | 20.0 | 19.2 | **17.9** |
| test_unseen | 10 | 10.8 | 10.8 | 11.0 | 10.8 | 10.6 | 10.8 | **10.2** |
| test_unseen | 20 | 5.7 | 5.7 | 5.6 | 5.8 | 5.7 | 5.5 | **5.4** |

Paired differences (fusion − other; * = CI excludes 0):
- **vs dasanchor (the comparison model):** −2.0 / −1.5* / +0.4 / −1.2* seen; −0.6 / −0.7 / −0.0 / −0.0 unseen.
  - A small gain on the training families only.
- **vs `demucs_m4_aligned + cascade_m4a_2k`:** +0.4 / −0.7 / +1.4* / −0.3 seen; **+3.0*** / +1.1 / +0.6 / +0.3 unseen.
  - **Fusion does not reach the plain cascade on the held-out family.**
- **vs demucs2das (Demucs token replaced by delay-and-sum):** −1.4 / −2.1* / −0.2 / +0.0 seen; −2.6* / −1.4* / −0.2 / +0.1 unseen.
  - **The model uses the Demucs token,** most at low SNR on the held-out family.
- **vs das123:** |Δ| ≤ 0.4, none significant. The hydrophones are unused, as in dasanchor.
- **vs feoff:** −3.0* / −2.2* / −0.5 / −0.3* seen; −3.2* / −1.0* / +0.2 / +0.0 unseen. The front end's correction matters here.
- **vs `DAS + das_2k`:** significant only at seen 5 dB (−1.5*).
- **Reading:** feeding the Demucs output in as a token, with the residual still anchored on delay-and-sum, recovers only part of
  what the cascade gets by feeding Demucs directly to the adapter. This is the laptop's "anchor + small residual" limit
  (residual RMS 0.038).
- Single seed. The alignment inside demucs_m4_aligned was designed after seeing test_unseen.

### `whisper_lora_cbf_2k` (overnight 2f, replacing `whisper_lora_enc_das_v2` per the user; laptop handoff, scored on AWS)

A learned complex beamformer in Whisper's STFT domain:
- per-bin weights w_c(t, f) = 1/4 + Δ over the 4 hydrophones;
- the hydrophones are first aligned per utterance exactly as for `demucs_m4_aligned`;
- the beamformer feeds an encoder LoRA.

Test inputs were written with the laptop's `scripts/align_rx.py` to `data/scratch/aligned4` (new folder, nothing overwritten).
There were 0 clipped samples in val and in both test sets. New evaluator modes, TDD:
- `rx_aligned` / `rx_aligned_h0copy`;
- recognizer `<key>_winit`, which calls `fe.reset_weights()` so the beamformer weights are 1/4.

Val checks:
- the model: 20.72% (laptop 20.74%);
- winit: 20.61% (laptop 20.58%);
- h0copy: 28.49% (laptop 28.57%).

Seed 230.

| split | SNR | **cbf** | winit control (weights = 1/4) | h0copy control | DAS + enc_das_2k | m4_aligned + cascade_m4a_2k |
|---|---|---|---|---|---|---|
| test_seen | 0 | 48.6 | 48.6 | 66.4 | 49.4 | **48.2** |
| test_seen | 5 | 27.5 | **27.4** | 38.8 | 28.8 | 27.5 |
| test_seen | 10 | 14.6 | 14.8 | 21.6 | 15.7 | **14.0** |
| test_seen | 20 | 7.8 | 7.6 | 8.5 | **7.5** | **7.5** |
| test_unseen | 0 | 37.0 | 37.6 | 53.9 | 38.0 | **33.5** |
| test_unseen | 5 | 20.3 | 19.9 | 29.2 | 19.9 | **17.9** |
| test_unseen | 10 | 10.4 | **10.1** | 15.4 | 10.4 | 10.2 |
| test_unseen | 20 | 6.2 | 6.0 | 6.7 | 5.8 | **5.4** |

Paired differences (cbf − other; * = CI excludes 0):
- **vs `DAS + enc_das_2k` (the requested pairing):** −1.3 to +0.4, none significant. **Tied.**
- **vs winit:** −0.6 to +0.4.
  - Only unseen 20 dB is borderline (+0.2, CI [+0.0, +0.4]).
  - **The learned beamformer weights add nothing.** The model is equivalent to the mean of the
    aligned hydrophones plus a trained encoder LoRA, as the laptop found on val.
- **vs h0copy:** significant at 7 of 8 points (0 dB: −17.8 seen, −16.9 unseen). The aligned array, not the adapter alone, is what matters.
- **vs the m4_aligned cascade:**
  - Tied on test_seen.
  - Significantly worse on test_unseen at 0, 5 and 20 dB (+3.5*, +2.4*, +0.8*).
  - The learned Demucs enhancer on the same aligned channels does more than averaging them.
- The alignment used here is the one designed after seeing test_unseen (see the P3a caveat).

## Post-freeze (exploratory, 2026-12-04 after 11:45 PT; outputs in results/post_freeze/)
Nothing frozen was modified. Existing data, splits, manifests and results files are unchanged; this section is append-only.

### test_unseen_pink: a second held-out test set on pink_1 (laptop, rsynced to AWS 12:20)
- **Inventory** (`results/post_freeze/channels_with_pink.csv`; the pink_1 row is identical to the one in the frozen `results/channels.csv`):
  - pink_1: moored, Kochi Prefecture; fc 6.0 kHz, B 4.0 kHz (valid band 4–8 kHz), 24 hydrophones, 57.25 s, phi_hat tracking.
  - 1600 delay taps at 8 kHz = **200 ms delay spread**; noise models pink_noise_1 and pink_noise_2 (pink_noise_3 belongs to pink_3, M = 21).
  - **Usable:** B ≥ 3.6 kHz, ≥ 4 hydrophones, matching noise model. Speech occupies f_shift + [300, 3400] = 4.45–7.55 kHz, 450 Hz inside each band edge.
- **Generation:** `data/processed_v2/test_unseen_pink/`.
  - Same 200 test-clean utterances (test manifest) × 4 SNRs (0/5/10/20 dB) = 800 examples, hydrophones 0–3, pink_1's whole duration.
  - Same code path and fixed definitions, chirps saved.
  - New config key `channels.extra_test_splits`; `runs.pink` stays [] so test_unseen keeps its meaning.
  - Seeds = SHA-256 of (base seed, "test_unseen_pink", utterance id), so the channel draws are independent of test_unseen's.
  - The 200 clean targets are byte-identical to test_unseen's.
- **Gap guard not changed (60 ms against the 200 ms spread):** every row has `gap_chirp_echo_contaminated = True`.
  - Measured: gap power at 20 dB SNR is −19.82 dB relative to the same utterance at 0 dB, against −20.00 for black (pure noise).
  - So the chirp echoes in the gap are about 34 dB below the noise at 0 dB SNR and about 14 dB below it at 20 dB: roughly 4% of the gap power in 20 dB examples.
  - The gap still mostly measures noise, but gap-based methods (Wiener, noise FiLM) see a slight echo bias at high SNR.
- **QA** (`results/post_freeze/qa_test_unseen_pink.json`):
  - SNR: measured = requested within 4e-15 dB.
  - Alignment: 0 failures, 0 truncated; corr peak min 0.25, median 0.43 (threshold 0.15; per SNR 0 → 20 dB medians 0.31 / 0.40 / 0.46 / 0.49);
    lag 595–666 samples (37–42 ms; the search window is 0.2 s); residual −1..0 samples.
  - Clipping: none. rx_gain = 1 for all; no full-scale samples in rx, gap, chirp or clean; max |rx| 28,253.
  - Noise files: pink_noise_1 368, pink_noise_2 432 examples.
- **Rsync:** `aws:~/data/processed_v2/test_unseen_pink/` (new folder), 2601 files, SHA-256 verified.

### whisper_lora_array_v2_2k seed repeats: seeds 231 (_s2) and 232 (_s3) (laptop, handed to AWS 12:30)
- **Setup:**
  - Identical to the original (seed 230) except the seed: same data, design, recipe (encoder LoRA r 16, AdamW 5e-4, gate lr 1e-2, batch 16, 372 steps), checks and controls.
  - Same code as the original (d0c2337), run by `scripts/run_v2_seeds.sh`.
  - The configured training_cutoff was overridden on the CLI only; the config file is unchanged.
  - Val only; no test set read on the laptop. Neither run was interrupted.
- **Checks:**
  - Step 0 = 25.36% (delay_and_sum → plain small.en) on each seed.
  - `best_wer.pt` reloads reproduce the logged val WER exactly; peak GPU 5.89 GiB.
- **Val WER (all 200):** "best" is the checkpoint handed off; "mean" is the mean of the evaluations at steps 124/248/372.

| seed | evals 124 / 248 / 372 | best | mean | h1–h3 → das copies | front end off | gate |
|---|---|---|---|---|---|---|
| 230 | 22.01 / 20.26 / 19.88 | 19.88 | 20.72 | 21.20 (+1.32) | 21.66 | 0.729 |
| 231 | 20.72 / 20.61 / 20.45 | 20.45 | 20.59 | 21.10 (+0.65) | 22.15 | 0.735 |
| 232 | 21.58 / 20.37 / 20.74 | 20.37 | 20.90 | 21.15 (+0.78) | 21.80 | 0.709 |
| mean ± SD | | **20.23 ± 0.31** | 20.74 ± 0.15 | +0.92 ± 0.36 | 21.87 ± 0.25 | 0.724 ± 0.014 |

- **Comparisons (3 seeds each):**
  - dasanchor: 20.89 ± 0.26 (h1–h3 → das ≤ +0.14 on every seed).
  - das → enc_das_2k: 21.18 ± 0.37.
  - v2 is 0.66 points better than dasanchor, about 2× the seed SD.
- **Selection weights, all val (h0 / h1 / h2 / h3 / das):**
  - 230: 0.226 / 0.196 / 0.199 / 0.219 / 0.160;
  - 231: 0.240 / 0.191 / 0.185 / 0.237 / 0.146;
  - 232: 0.223 / 0.196 / 0.194 / 0.216 / 0.170.
  - The pattern is the same on every seed and in every SNR bin: h0 and h3 (outer elements) highest, das lowest; s2 is the most peaked at 5–10 dB.
  - Per-SNR weights are in each seed's README.
- **Hydrophone use is weaker than seed 230 suggested:**
  - The h1–h3 → das cost is +0.65 and +0.78 on the new seeds, both under the 0.8 bar used for the fusion-branch rule (seed 230: +1.32).
  - It is still 5× dasanchor's cost on every seed, so v2 does use the individual hydrophones, but by under a point.
- **Other controls:**
  - Single-hydrophone das copies, h1 / h2 / h3: 231 20.29 / 21.01 / 20.96; 232 20.45 / 19.91 / 20.64.
  - h0 → anchor: 22.44 (231) and 22.42 (232).
- **Handoff:** `checkpoints/whisper_lora_array_v2_2k_{s2,s3}/` (best_wer.pt, config, logs, controls.json, README) rsynced to AWS, SHA-256 verified.
  - Score them like the original (5-channel `rx_das` input).
  - Report as mean ± SD over 3 seeds, paired seed by seed against dasanchor and enc_das_2k; controls `_das123` and `_feoff` per seed.

### AWS post-freeze scoring: pink for all requested systems, array_v2 3 seeds, controls, hydrophone diversity (AWS, finished 00:19 UTC Dec 5)
Full write-up with all tables: **`results/post_freeze/post_freeze_summary.md`**. Rows in `results/post_freeze/results.csv`, pairs in
`results/post_freeze/compare_*.csv`, diversity table in `results/post_freeze/hydrophone_diversity.{md,csv}`. Frozen files untouched.
- **What ran:** on `test_unseen_pink` (data/processed_v2), exactly as test_unseen: raw, delay-and-sum, demucs_m4_aligned,
  demucs_m4_aligned → cascade_m4a_2k (3 seeds), delay-and-sum → enc_das_2k (3), array_v2 (seed 230), dasanchor (3), whisper_lora_2k on raw;
  plus raw_h1–h3 and the oracle best single hydrophone. array_v2 seeds 231/232 on all three test sets (val check on AWS 20.39 / 20.37%,
  laptop 20.45 / 20.37), with `_das123` and `_feoff` controls per seed on all three test sets.
- **Naming deviation:** the new seeds are `whisper_lora_array_v2_2k_s2/_s3` (matching the frozen `whisper_lora_array_v2_2k`, so they pool
  as 3 seeds), not the README's suggested `delay_and_sum+whisper_lora_array_v2_2k_s2`.
- **Results (WER %, 0 / 5 / 10 / 20 dB, mean ± SD over 3 seeds):**
  - pink: array_v2 **48.3 / 27.8 / 15.2 / 8.2**; cascade 55.9 / 32.4 / 19.3 / 9.3; delay-and-sum → enc_das_2k 56.8 / 33.0 / 20.9 / 9.0;
    dasanchor 57.6 / 32.7 / 19.1 / 9.2; raw 86.3 / 52.0 / 28.9 / 11.0.
  - array_v2 − cascade at 0 dB: seen −3.9 / −2.5 / −2.3, black +3.2 / +4.3 / +5.2 (all *), pink −8.6 / −8.9 / −5.4 (all *).
  - cascade − delay-and-sum → enc_das_2k: significant on black (−4.5 / −3.9 / −5.5 at 0 dB), tied on pink (no significant cell).
  - Controls: replacing h1–h3 by delay-and-sum copies costs +5.1 to +6.2 at 0 dB on pink and on the training families (+3.1 to +8.1)
    but ≤ 1 point on black; front end off costs ≈ +12 at 0 dB on pink.
  - Hydrophone diversity: aligned h0 vs h1–h3 correlation at 20 dB is 0.99 on black and 0.60 on pink (purple 0.53, yellow 0.85, blue 0.88);
    the oracle single hydrophone gains nothing over delay-and-sum on pink at 0–5 dB (+4.0 / +0.1).
- **Gap/chirp:** none of these systems reads `_gap` or `_chirp`, so pink's gap contamination (all rows flagged) affects nothing here.
- **Surprises:** (1) the held-out conclusion flips with the second family: the cascade is best on black, array_v2 on pink; pooled over
  all 12 test cells array_v2 is best (22.0 vs 23.4). (2) array_v2's pink gain is only partly from h1–h3 (≈ 5.5 of ≈ 12 points at
  0 dB); the rest comes from the front end on h0 + delay-and-sum alone; which of the three v2 changes matters was not isolated.
- **Caveats:** post-freeze, exploratory; one pink run, same 200 utterances as black; one runaway transcript (delay-and-sum →
  enc_das_2k seed 230, pink 10 dB, 223 errors on 6 words) inflates that cell by ≈ 6 points; controls are out-of-distribution inputs.
- **Fix:** `evaluate.py --compare` overwrites per call, so pink calls had replaced the seen/black rows of shared pair files;
  regenerated with `scripts/post_freeze_compare.py` from cached transcripts only (192 logged cells match exactly).
