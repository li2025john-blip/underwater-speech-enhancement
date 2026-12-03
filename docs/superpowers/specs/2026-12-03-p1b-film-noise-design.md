# P1b — Noise-gap FiLM conditioning (design, 2026-12-03)

User instruction (2026-12-03): go ahead with P1b using the P1a configuration (ASR-aware loss,
λ = 0.1), initialized from dns64, with the same time budget as P1a so the comparison is fair;
notify when done. The user opted out of intermediate questions, so the choices below marked
**(builder's call)** were made by the builder and are listed in `results/final_notes.md`.

## Intent
Test whether telling Demucs what this example's noise looks like (the saved 190 ms noise-only
`_gap`, hydrophone 0) improves Whisper WER over `demucs_asr`, and whether the model actually uses
that information (mismatched-probe control).

## Goals / non-goals / anti-goals
- Goal: `demucs_film_noise` and `demucs_film_noise_mismatch`, scored on both test sets through
  `evaluate.py`, with paired comparisons against `raw`, `demucs_ft_wer`, `demucs_asr` (the previous
  ablation step) and between the matched and mismatched variants.
- Non-goals: chirp conditioning (P2b), M = 4 input, the larger P0+ training set, any loss change.
- Anti-goals: any test-set use before final scoring; any training start after the cutoff
  (2026-12-04 15:45 UTC).

## Model
- `FiLMDemucs(demucs, emb_dim=64)` in `src/film.py`. It reproduces `denoiser.demucs.Demucs.forward`
  exactly, but after each of the 5 encoder layers applies `h' = γ(z) ⊙ h + β(z)` per channel
  (broadcast over time). `γ, β` are `Linear(64, C)` layers with zero weights; the γ bias is 1 and
  the β bias is 0, so at initialization the output equals dns64 exactly.
- Noise encoder: a 1-D CNN on the gap waveform, mean-pooled over time, then `Linear` → z (64-d).
  **(builder's call)** The gap is divided by the same `floor + std(input)` that Demucs uses to
  normalize the input, so z sees the noise level *relative to* the received signal (an SNR cue),
  not only the absolute level.
- The level tie (`LevelTied`) is kept on the output, as in P1a.

## Training (P1a configuration)
- Loss `L_ASR + 0.1 · L_STFT`. Init dns64, full fine-tuning, Adam, fp16 autocast + GradScaler,
  batch 32, 4 s crops, train split (original 2000 utterances, `data/processed`), hydrophone 0.
- The gap is the whole saved `_gap` file (3040 samples, the same for every crop of an utterance).
- **(builder's call)** Learning rate: 1e-5 for the dns64 parameters (as P1a), and 1e-4 for the new
  noise-encoder and FiLM parameters. They start from zero/random, and at 1e-5 they would barely
  move in the budget. Cost if wrong: the comparison with P1a is confounded only through the new
  parameters; the shared parameters see the same settings.
- **Time budget (user: same as P1a):** the full run gets the same training wall-clock as the P1a
  full run (3 h 13 min of `--stop-at`). There is a 12-minute pilot first, on a 500-utterance subset
  (loss falls, memory fits, level stable, γ/β move away from identity).
- Checkpoints `best.pt` (val loss) and `best_wer.pt` (val WER on all 200, every 2 epochs);
  `demucs_film_noise` = `best_wer.pt`, as for `demucs_asr`.
- The log adds `film_dev`: the mean |γ − 1| + |β| on the val batches, to show whether conditioning
  is used.

## Mismatched-probe control (evaluation only)
`demucs_film_noise_mismatch`: the same checkpoint, but each example's gap is replaced by the gap of
another example from the same split, drawn uniformly among examples with a different `utt_id`.
**(builder's call)** A different utterance, not just a different SNR, so the donor's noise shape
differs too. The draw is seeded (`baselines.mismatch_seed`) and the pairing is saved to
`results/outputs/demucs_film_noise_mismatch/{split}/donors.csv`.

## Left to the builder
Noise-encoder widths, pilot subset size, and the extra log column.
