# Milestone notes (2026-11-10)

What ran today, the final numbers, and the surprises. Every number below comes from
`scripts/evaluate.py`. The full rows are in `results.csv`, the paired comparisons are in
`compare_*.csv`, and the figures are `wer_vs_snr.png` and `train_curves.png`.

## Dataset (`dataset_summary.csv`)

| split | families | utterances | examples | hours (all examples) |
|---|---|---|---|---|
| train | purple 647, yellow 664, blue 689 | 2000 | 2000 | 4.50 |
| val | purple 59, yellow 72, blue 69 | 200 | 200 | 0.35 |
| test_seen | purple 76, yellow 59, blue 65 | 200 | 800 (×4 SNRs) | 1.42 |
| test_unseen | black 200 | 200 | 800 (×4 SNRs) | 1.42 |

- **Alignment:** 1 example is flagged as an alignment failure (train, purple_4, −4 dB, correlation
  peak 0.138), and none is truncated.
- **test_unseen is black only.** The pink channel files were never downloaded.
- **SNR grid:** the test SNR grid is 0/5/10/20 dB. −5 dB was dropped because raw WER saturated at
  ≥93% at −5 dB in the A4 check.

## Methods

All methods use hydrophone 0 and are scored with the same Whisper settings (`small.en`, greedy,
English normalizer, corpus WER, 1000-utterance bootstrap with 95% intervals; the resamples are
paired across methods).

| method | what it is |
|---|---|
| `raw` | received audio, unchanged |
| `wiener` | decision-directed STFT Wiener filter (512/128 Hann, gain floor 0.1, α 0.98). The noise PSD is estimated from each example's gap. The values were set beforehand and not tuned. |
| `demucs_zeroshot` | released `dns64`, no training |
| `demucs_ft_run1` | run 1: lr 1e-4 (the spec value), best validation loss at epoch 10, scored with level tying (see below) |
| `demucs_ft_wer` | run 2: lr 1e-5, level-tied, `best_wer.pt` = epoch 30 (lowest val WER, 38.2% on all 200 val utterances) |
| `demucs_ft_loss` | run 2: `best.pt` = epoch 124 (lowest val loss, 6.102; val WER 40.7%) |
| `channel_only` | noise-free replay through the channel, recovered exactly from two SNRs of the same utterance. It shows what the channel alone costs. |
| `clean_target` | the band-limited clean target: Whisper's floor |

**Fine-tuning setup.** Full fine-tuning of `dns64` (all parameters trainable), batch size 16, random
4 s crops, Adam, bf16 autocast. The loss is a multi-resolution STFT **magnitude** loss (spectral
convergence + log-magnitude L1, FFT sizes 512/1024/2048). There is no waveform term, and each
signal is RMS-normalized before the loss. Run 2 trained for 127 epochs, from 16:48 to the 19:30 stop.

## Results: WER (%), families combined, SNR 0 / 5 / 10 / 20 dB

| method | test_seen | test_unseen |
|---|---|---|
| raw | 74.0 / 45.5 / 24.0 / 9.3 | 72.2 / 34.1 / 17.5 / 7.4 |
| wiener | 74.4 / 45.0 / 24.8 / 8.9 | 67.9 / 35.5 / 18.6 / 6.8 |
| demucs_zeroshot | 107.0 / 77.7 / 65.3 / 33.1 | 85.3 / 57.3 / 36.3 / 13.6 |
| demucs_ft_run1 | 94.8 / 60.0 / 34.1 / 12.4 | 74.8 / 49.2 / 24.6 / 7.8 |
| **demucs_ft_wer** | 90.1 / 58.6 / 32.2 / 10.2 | 77.2 / 45.6 / 22.8 / 7.6 |
| demucs_ft_loss | 87.3 / 57.2 / 32.6 / 10.6 | 77.5 / 44.0 / 23.8 / 7.5 |
| channel_only (no noise) | 5.6 | 4.4 |
| clean_target | 4.3 | 4.3 |

**Paired differences** (WER points, 95% CI):

- **demucs_ft_wer − raw, test_seen:** +16.0 [10.9, 22.6], +13.1 [10.3, 16.0], +8.2 [6.1, 10.6],
  +0.9 [0.0, 1.9].
- **demucs_ft_wer − raw, test_unseen:** +5.0 [−7.6, 14.7], +11.5 [9.3, 14.2], +5.2 [3.3, 7.2],
  +0.2 [−0.7, 1.0].
- **demucs_ft_wer − demucs_zeroshot:** between −6.0 and −33.1 points. Every interval excludes 0
  except test_unseen at 0 dB [−19.2, +1.1].
- **wiener − raw:** every interval includes 0.

**STOI (raw → demucs_ft_wer):**

- test_seen: 0.536 → 0.646 at 0 dB; 0.782 → 0.842 at 20 dB.
- test_unseen: 0.562 → 0.691 at 0 dB; 0.838 → 0.892 at 20 dB.

## Main findings

1. **No enhancer beats raw on WER.**
   - Fine-tuning fixes most of the zero-shot damage (up to 33 points better on test_seen).
   - The best fine-tuned model is still worse than raw at 0–10 dB.
   - At 20 dB it is within noise of raw (+0.9 on test_seen, +0.2 on test_unseen).
   - Wiener has no measurable WER effect.
2. **STOI and the training loss improve while WER does not.**
   - Every Demucs variant raises STOI above raw at every SNR.
   - In run 2, validation loss fell steadily (8.82 → 6.10), while validation WER stopped improving
     after about epoch 20. From there it swung between 38% and 52% between checks and never reached
     raw's 36.0% (`train_curves.png`).
   - The lowest-loss checkpoint (epoch 124) and the lowest-WER checkpoint (epoch 30) score about the
     same on test. The magnitude loss is not aligned with what Whisper needs, which motivates the
     ASR-aware loss (future work).
3. **The noise, not the channel, is the hard part.**
   - The noise-free channel costs only 1.3 points over the clean target on test_seen [0.7, 2.0] and
     0.1 on test_unseen.
   - Noise then adds 3.7 (20 dB) to 68 (0 dB) points.
4. **Zero-shot Demucs deletes channel-distorted speech.**
   - At 20 dB on test_seen its deletion rate is 13.7 points against raw's 1.0. At 0 dB it also
     inserts heavily (26.6 vs 9.1).
   - Fine-tuning brings 20 dB deletions down to 1.1, the same as raw.
   - At low SNR the fine-tuned model's extra errors are mostly substitutions and insertions
     (insertions 14.1 vs raw 9.1 at test_seen 0 dB).
5. **Held-out (black) is easier than seen at 5–10 dB** for raw and for every method. The held-out
   test is one family, so this is a property of the black channel, not evidence of generalization.

## Surprises and deviations from the spec

- **Run 1 diverged at the spec's lr of 1e-4.**
  - The RMS-normalized loss is scale-invariant, so nothing held the output level. It drifted
    +29 dB by epoch 10 and +99 dB by epoch 35, which broke Whisper's log-mel input. Train loss then
    rose from 6.02 to 7.09, and val WER reached about 99.8%.
  - The level explains only about 2 points of the WER at epoch 10.
  - Fix (user-approved): a `LevelTied` wrapper scales the output to the input's RMS (no trainable
    parameters, and it doesn't affect the loss), and lr drops to 1e-5. Run 1's epoch-10 checkpoint is
    scored with level tying as `demucs_ft_run1`.
- **Two checkpoints from run 2 are scored:** best validation loss (`demucs_ft_loss`) and best
  validation WER (`demucs_ft_wer`). Validation WER uses all 200 val utterances every 2 epochs; the
  spec said 50. `best_wer.pt` is picked from 64 noisy checks, so its 38.2% val WER is optimistic. The
  test numbers are the honest ones.
- **Other approved changes:** batch size 16 (the spec said start at 8), an epoch-0 zero-shot
  reference row in the training log, and the per-example RMS normalization before the loss.
- **Phase-compensated SI-SDR** (`si_sdr_pc`) is reported instead of plain SI-SDR, because carrier
  phase wanders 100–300° per 250 ms. Even so it stays near −2 dB for every method, so it barely
  separates them.
- **Test sets were used only for final scoring.** Every training and checkpoint-selection decision
  used the train and val splits.

## Remaining work

ASR-aware loss, multi-hydrophone input, WaveNet-style model, chirp/oracle equalizers,
LoRA-fine-tuned Whisper, pink channels, a larger training set and a frozen-encoder ablation.
