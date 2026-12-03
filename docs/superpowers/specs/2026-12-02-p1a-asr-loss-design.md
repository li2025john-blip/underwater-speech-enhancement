# P1a — ASR-aware loss for Demucs fine-tuning (design, approved 2026-12-02 19:45 PT)

## Intent
Fine-tune dns64 so its output is easier for the *frozen* evaluator (Whisper `small.en`) to read,
not merely closer in spectral shape to the clean target. The milestone STFT-only fine-tune
(`demucs_ft_wer`, val WER 38.2%) did not beat raw (val 36.0%); P1a tests whether matching
Whisper encoder features fixes that.

## Goals / non-goals
- Goal: `demucs_asr`, scored on both test sets through `scripts/evaluate.py`, with paired
  comparisons against `raw` and `demucs_ft_wer`.
- Non-goals: changing the evaluator, the test sets, or any fixed definition; FiLM, LoRA, M=4.
- Anti-goal: anything that touches the test sets before final scoring.

## Loss
`L = L_ASR + λ · L_STFT`
- `L_STFT`: existing RMS-normalized multi-resolution STFT magnitude loss (`mrstft_loss`), float32.
- `L_ASR = mean ‖E(ŷ) − E(y)‖²` over tokens and channels, E = frozen Whisper `small.en` encoder
  (same weights as the evaluator), behind a differentiable float32 re-implementation of
  `whisper.log_mel_spectrogram` with the dynamic-range clamp taken **per example** (Whisper's
  version takes the max over the whole tensor, which would couple batch items).
- Level: ŷ and y are each scaled to the clean-target RMS (−30 dBFS, `clean_target`) over the crop
  before the log-mel, so the ASR term compares content, not level. The level tie (`LevelTied`)
  stays on the model output.

## Short crops (approved: trimmed position table)
The 4 s crop gives 400 mel frames → 200 encoder tokens. The encoder runs its own forward pass with
`positional_embedding[:200]` instead of asserting a 1500-token input; the **same** trimmed pass is
used for ŷ and y. Tolerance check: features from the trimmed pass vs. the standard 30 s pass
(crop zero-padded to 30 s, `pad_or_trim`) on the same 200 tokens, on val utterances; report
relative L2 error and cosine similarity. Evaluation is unchanged (standard Whisper, `asr.py`).

## Precision (approved)
T4 has no fast bfloat16: autocast float16 + `torch.amp.GradScaler`. Demucs and the Whisper encoder
run under autocast; the level tie, RMS normalizations, log-mel front end and both loss terms run
in float32 outside autocast. GradScaler overflow skips are counted and logged per epoch.

## Training
- Init dns64, full fine-tuning, Adam lr 1e-5, batch as large as fits (measured), 4 s crops as
  Block 3, train split only, hydrophone 0.
- The Whisper model object is shared between the loss (encoder only, frozen, eval mode) and the
  val-WER transcription, so only one copy is on the GPU.
- Checkpoints `latest.pt`, `best.pt` (lowest val total loss on fixed crops), `best_wer.pt`
  (lowest val WER). Log train/val total loss and both components, val WER, amp skips.
- Pilots: λ ∈ {0.1, 1}, ~15 min each, val WER on the fixed 50-utterance subset; pick the lower.
- Full run: chosen λ, val WER on all 200 every 2 epochs, inside tmux `demucs_asr`.
- Fallback: val WER not below 38.2% after 2 h → stop, score best checkpoint, record.
- Score `best_wer.pt` as `demucs_asr` (model selection by val WER, as `demucs_ft_wer`).

## Left to the builder
Batch size, λ-pilot train subset size, val-WER cadence in pilots.

## Tolerance check result (2026-12-03)
Stated tolerance for "matches the 30 s pass": median relative L2 <= 0.10 and cosine >= 0.99 on the
same 200 tokens. **Not met:** median rel. L2 0.33 (max 0.37), cosine 0.94 (22 val crops,
`results/asr_feature_gap.csv`). The trimmed pass is used anyway (approved design) because it is
applied identically to output and target; the loss therefore matches features of a *trimmed*
encoder, not exactly the evaluator's 30 s view. float16 adds rel. L2 0.0014.
