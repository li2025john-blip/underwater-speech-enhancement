# demucs_m4 scoring, array baselines, cascade LoRA, P3b (design, 2026-12-04)

The user's instructions (2026-12-04) are detailed and ordered, so there was no question round.
Choices marked **(builder's call)** were made by the builder and are recorded in final_notes.md.

## 1. `demucs_m4` scoring
`baselines.py` gets a 4-channel branch. The `demucs_m4` input is all 4 channels of `_rx.flac`.
The model is `widen_first_conv(dns64, 4)` + `best_wer.pt`, run level-tied in float32 without
autocast (as validated on the laptop).

## 2. Array baselines (plain Whisper)
- **`raw_h1`, `raw_h2`, `raw_h3`:** hydrophone k unchanged (`raw` is h0). Each is scored by
  `evaluate.py`.
- **`best_single_hydrophone` (oracle):** for each test example (an utterance at one SNR), the
  hydrophone whose plain-Whisper transcript has the fewest word errors.
  - Ties go to the lowest index.
  - It is an upper bound by construction: it selects on the test references and is labelled as
    such.
  - **(builder's call)** The selection is per example id, not per utterance across SNRs, which is
    the finest reading of "per utterance".
  - The folder holds copies of the chosen files with their cached transcripts and signal
    metrics. The audio hashes are the same, so `evaluate.py` reuses the caches without
    re-transcribing; `choice.csv` records the picks.
- **`delay_and_sum`:** **(builder's call)**
  - Each hydrophone k is aligned to h0 by the integer lag maximizing |cross-correlation| of the
    analytic signals (searched within ±`baselines.das.max_lag_ms`).
  - Its carrier phase is then aligned to h0 every 250 ms: per segment, the angle of
    Σ a0·conj(ak), with 50% Hann overlap-add.
  - The aligned channels are then averaged.
  - Why: the channels are SSB-downconverted audio whose carrier phase differs between hydrophones
    and wanders 100–300° per 250 ms. A plain integer-delay sum would partly cancel.

## 3. Cascade without retraining
`demucs_m4+whisper_lora_2k`: a named run with audio from `demucs_m4` and recognizer
`whisper_lora_2k`.

## 4. Cascade-trained LoRA (`whisper_lora_cascade_m4_2k`)
- demucs_m4 enhances `data/processed/{train,val}` (all 4 channels, excluding the flagged train
  example) into `data/enhanced_demucs_m4/{split}/{id}_rx.flac` (mono). Metadata is copied with
  `rx_path` unchanged, and clean/gap are not copied.
- `train_whisper_lora.py` is then run with a `whisper_lora_cascade_m4_2k` section that is
  identical to `whisper_lora_2k` except `data_root`.
- **Hardware deviation (to measure):** the laptop trained in bfloat16 autocast; the T4 has no
  native bf16. If bf16 is unusably slow on the T4, use float16 autocast. That is the only
  difference, and it would be recorded.
- Fairness check as before, checkpoint by enhanced-val WER (all 200).
- Test inputs are demucs_m4's test outputs from step 1 (named run, audio from `demucs_m4`).

## 5. P3b
The `train_m4` configuration on processed_v2 train, excluding the 5 align_fail examples, with
checkpoint by val WER. **(builder's call)** The T4 fits batch 32 without accumulation, so
`micro_batch` is unset if memory allows: the same gradient, faster. The training window is the
same 193 min as P1a/P1b.

## Not in scope here
P2b (only if time remains, after asking); scoring `whisper_lora_array_2k` when it arrives.

## Revision 2026-12-04 03:10 UTC (user decision after the demucs_m4 test_unseen failure)
- **Finding (from test scoring):** in the held-out black array, adjacent hydrophones are near copies
  with alternating polarity (corr with h0 −0.88/+0.98/−0.95). demucs_m4's first conv still averages the
  channels, so speech cancels (the 4-channel mean keeps 15% of h0's RMS). **The alignment below was
  designed after observing test_unseen;** this is recorded in final_notes.md.
- **A. `demucs_m4_aligned` (evaluation only, the existing checkpoint).** Per utterance, each hydrophone k
  is shifted by the integer lag and rotated by the single complex phase of the peak of the analytic
  cross-correlation with h0 (|lag| ≤ `baselines.align.max_lag_ms`, peak chosen by magnitude, so a sign
  flip is a phase of π). Then the existing demucs_m4 runs on the aligned 4 channels. Nothing is tuned on
  test data. Scored paired against demucs_m4, raw, best_single_hydrophone and delay_and_sum. Report
  before continuing.
- `delay_and_sum` already picks the lag by |complex correlation| and aligns phase per 250 ms, so it
  handles sign and phase (pinned by a polarity-flip test).
- **B (if A repairs test_unseen): P3b = `demucs_m4_aligned_large`.** demucs_m4's config on processed_v2
  train (minus the 5 align_fail), with the same alignment at training and inference plus a random phase
  rotation per hydrophone as augmentation. If A doesn't repair test_unseen: report and wait.
- **C.** Step 4 (cascade LoRA) uses the aligned model if B goes ahead; otherwise it is skipped. **P2b is dropped.**
