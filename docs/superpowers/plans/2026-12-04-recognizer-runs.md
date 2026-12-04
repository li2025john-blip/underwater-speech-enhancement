# Recognizer runs Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans. Steps use checkbox syntax.

**Goal:** Let evaluate.py score a method's audio with a LoRA recognizer under a new result name.
**Architecture:** `run.json` per named run; `score_examples` resolves the audio folder and caches;
`recognizer_asr(cfg, name)` builds the transcriber. **Spec:** docs/superpowers/specs/2026-12-04-recognizer-runs-design.md

## Global Constraints
- Whisper settings unchanged (small.en, temperature 0, en, no previous text, EnglishTextNormalizer).
- Test sets are used for final scoring only; the loading check runs on val.

## Review Focus
- Re-registering a name with a different recognizer or audio source must fail, not silently mix caches (test).
- A changed audio file in the audio folder must invalidate the run's cached transcript (covered by the SHA key; test).
- `--compare` between a plain method and a named run uses each one's own recognizer (test).

### Task 1: named runs + recognizer
**Files:** `scripts/evaluate.py`, `src/asr.py`, `configs/data.yaml`, `tests/test_evaluate.py`
**Interfaces:**
- `register_run(outputs_root, name, audio_from, recognizer, checkpoint=None)`
- `read_run(outputs_root, name) -> dict | None`
- `recognizer_asr(cfg, name) -> asr callable`
- `transcribe(audios, cfg, model=None)`
- CLI `--audio-from`, `--recognizer`.
- [ ] Failing tests:
  - `test_named_run_reads_audio_from_other_method_and_caches_under_its_name`
  - `test_named_run_reuses_signal_metrics_of_its_audio`
  - `test_register_run_conflict_raises`
  - `test_named_run_redoes_transcript_when_audio_changes`
  - `test_compare_resolves_named_runs`
  - `test_transcribe_uses_given_model`
- [ ] Implement until they pass, run the full suite, commit.

### Task 2: loading check + scoring (operational)
- [ ] whisper_lora on val raw (n=200) reproduces 27.41%.
- [ ] demucs_asr+whisper_lora on both test sets; compares vs raw, demucs_asr, whisper_lora (needs
  whisper_lora scored); report to the user first.
- [ ] Then the rest of the user's list.
