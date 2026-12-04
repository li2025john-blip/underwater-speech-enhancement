# Recognizer option and named runs for evaluate.py (design, 2026-12-04)

The user asked for (2026-12-04): score the laptop's LoRA Whisper checkpoints through `evaluate.py`,
starting with "demucs_asr + whisper_lora" (whisper_lora on demucs_asr's enhanced test outputs), then
the LoRA rows, the clean-target controls and paired comparisons. They gave detailed instructions and
asked for results first, so there was no question round; the choices below are the builder's.

## Approach (the one sensible way; builder's call)
A **named run** separates the audio from the recognizer:
`evaluate.py --method demucs_asr+whisper_lora --audio-from demucs_asr --recognizer whisper_lora`.
- `outputs/<name>/run.json` records `{audio_from, recognizer, checkpoint}`. It is written once, and
  re-registering the name with different values is an error.
- Audio is read from `outputs/<audio_from>/<split>/`, not copied.
- Caches go to `outputs/<name>/<split>/`, keyed by audio SHA-1 as before. Signal metrics are seeded
  from the audio folder's own cache, because the same audio gives the same STOI and si_sdr_pc.
- `--compare A B` resolves each name through its `run.json`, so a stale transcript is always
  redone with that run's own recognizer.
- Recognizers: `whisper` (default, plain small.en, unchanged) or a key of `evaluation.recognizers`
  pointing to a LoRA `best_wer.pt`. That key is loaded into a fresh `small.en` with
  `src.lora.load_adapter`, using the same decode call and settings (`src.asr.transcribe`, now
  taking an optional model).
- Alternatives dropped:
  - copying or symlinking audio into new folders: duplicates 1600 files per run;
  - adding a recognizer column to results.csv: changes the schema every consumer reads.

## Checks
- Loading: whisper_lora through this path must reproduce the laptop's val WER (27.41%, all 200
  raw val) before any test scoring.
- Names: `whisper_lora`, `whisper_lora_2k`, `whisper_lora_enc_2k` (on raw), `clean_target+<lora>`
  (controls) and `demucs_asr+whisper_lora`.
