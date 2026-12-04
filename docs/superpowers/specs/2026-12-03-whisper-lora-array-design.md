# whisper_lora_array_2k — array-aware Whisper (design, approved 2026-12-03)

## Intent
whisper_lora_enc_2k (encoder-only LoRA on hydrophone 0, val WER 28.41%) plus a small per-frame
Transformer front end across the 4 hydrophones that adds a learned residual to hydrophone 0's
log-mel. Question: do the extra hydrophones help the recognizer, and does the model really use
them (not just the added parameters)? Log-mel magnitudes are polarity-invariant, so the black
family's alternating hydrophone polarity (which broke demucs_m4 on test_unseen) should not matter.

## Goals / non-goals
- Goal: train end-to-end on the original 2000 (minus 1 flagged), all 4 channels of `_rx.flac`;
  checkpoint by val WER (all 200); hand off to AWS with a README. Test sets never touched here.
- Non-goals: tuning beyond the spec, attention across time, decoder LoRA.
- Anti-goal: any difference from whisper_lora_enc_2k other than the front end (and its lr group).

## Approaches
Only one sensible way (spec fixed the architecture). Considered for the inference path:
(a) decode mel windows directly with `whisper.decode` — rejected, differs from the evaluator's
`model.transcribe` call; (b) **chosen**: replace `log_mel_spectrogram` inside `whisper.transcribe`
with a 4-channel version that applies the front end — the front end is frame-local, so it works
on transcribe's padded full-length mel and the decoding call is unchanged.

## Design
- Log-mel: Whisper's own `log_mel_spectrogram`, computed **separately per hydrophone** (each with its
  own max − 8 dB clamp and (x+4)/4 scaling). Why: hydrophone 0's channel stays bit-identical to the
  raw path, so the zero-init model equals whisper_lora_enc_2k's input exactly.
- Front end (per frame, attention across the 4 hydrophone tokens only): Linear 80→64 per token +
  learned hydrophone embedding (4×64); **2 pre-LN Transformer layers** (2 heads, MLP 64→256→64, GELU,
  dropout 0.1); mean pool over the 4 tokens; Linear 64→80 **zero-initialized** (weight and bias);
  output added to hydrophone 0's log-mel. ≈110k parameters. Hand-written attention so weights can be
  returned for analysis.
- Training: as whisper_lora_enc_2k (LoRA r 16, α 32, dropout 0.05, encoder q/k/v/out + fc1/fc2,
  timestamp targets, batch 16, grad checkpointing, bf16, 3 epochs, 100 warmup + cosine to 0.1,
  weight decay 0.01, eval every 124 steps). AdamW with two groups: LoRA 5e-4, front end 1e-4, both
  under the same warmup/cosine multiplier; gradient clipping 1.0 over all trainable parameters
  jointly (builder's call). Front end runs in float32 outside autocast (as at inference).
- Checks: fairness (front end at init + adapter disabled → val WER 35.986% exactly, hypotheses
  identical; mel difference exactly 0); parameter count; peak GPU memory; batch/accumulation.
- Evaluation-only controls on val with best_wer.pt: normal; h0 copied into all 4; h0 copied into
  h1, h2, h3 one at a time; front end residual off (reference). Attention: mean weight per key
  hydrophone, per layer/head, over speech frames. Report says attention ≠ usage (residual on h0 +
  mean pool); the copied-h0 control is the real test.
- Report best val WER and the mean over all 3 evaluations (eval cadence equals enc_2k's, so the
  checkpoint is picked from the same number of evaluations).
- Pilot ~10 min: 500 train utterances, WER on 50 val. Then full run in tmux `whisper_lora_array_2k`.
- Handoff README: loading, the replacement log-mel function for the evaluator, copied-h0 control on
  test sets, comparisons (whisper_lora_enc_2k, demucs_m4, demucs_m4_aligned, best single hydrophone),
  polarity note.
