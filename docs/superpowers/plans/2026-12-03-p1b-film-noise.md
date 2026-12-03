# P1b Noise-gap FiLM Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train `demucs_film_noise` (dns64 + noise-gap FiLM, P1a loss) and score it, along with its mismatched-gap control, on both test sets.

**Architecture:** `src/film.py` wraps a denoiser `Demucs` and replays its forward pass with FiLM after each encoder layer, driven by a CNN embedding of the gap. `train_demucs.py` passes gaps through when `train.film` is set. `baselines.py` builds the FiLM model for the film methods and feeds it the example's gap, or a donor's gap.

**Tech Stack:** torch 2.14 (/opt/pytorch), denoiser (dns64), Whisper small.en, pytest.

**Spec:** docs/superpowers/specs/2026-12-03-p1b-film-noise-design.md

## Global Constraints
- P1a configuration: `asr_lambda 0.1`, Demucs lr 1e-5, fp16 + GradScaler, batch 32, 4 s crops, hydrophone 0, init dns64, `data/processed` train (2000).
- The new parameters (noise encoder + FiLM) use lr `film_lr: 1.0e-4`. FiLM: `emb_dim: 64`; γ weights 0, bias 1; β weights 0, bias 0.
- Full-run training window = 193 min (the P1a `--stop-at` window). No training start after 2026-12-04 15:45 UTC.
- Method names: `demucs_film_noise`, `demucs_film_noise_mismatch`. Test sets only through `baselines.py` + `evaluate.py`.

## Review Focus
- Gap shorter or longer than 3040 samples: the encoder must accept any length ≥ its receptive field (test: lengths 1500 and 4000 both work).
- A silent (all-zero) gap must give finite output (test).
- A checkpoint must reload into a fresh `FiLMDemucs` strictly, and plain-demucs methods must still load as before (test via baselines `_demucs`).
- The mismatch donor never shares the `utt_id`, and the draw is deterministic (test).
- Resume must restore the two-group optimizer (covered by the train resume test with film on).

---

### Task 1: FiLMDemucs module
**Files:** Create `src/film.py`; Test `tests/test_film.py`
**Interfaces:** Produces `NoiseEncoder(emb_dim=64)`, `FiLMDemucs(demucs, emb_dim=64)` with `.forward(mix (B,1,T) or (B,T), gap (B,G)) -> (B,1,T)`, `.new_parameters() -> list[Parameter]`, `.last_film_dev: float` (mean |γ−1|+|β| of the last forward pass), `film_model(cfg) -> FiLMDemucs` (dns64 inside).
- [ ] Tests: `test_identity_at_init` (equals `demucs(mix)` exactly, atol 1e-6, tiny Demucs and random gap); `test_gap_changes_output_after_weights_move` (set the γ weight to nonzero → output depends on gap); `test_any_gap_length_and_silent_gap_finite` (1500 and 4000 samples, plus zeros); `test_grad_reaches_encoder_once_film_nonzero`; `test_state_dict_roundtrip_strict`.
- [ ] Run and watch them fail (ImportError); implement; run until they pass; commit.

### Task 2: Training with gaps
**Files:** Modify `scripts/train_demucs.py`, `configs/data.yaml`; Test `tests/test_train.py`
**Interfaces:**
- Consumes Task 1.
- Produces `load_gaps(cfg, data_root, split) -> {id: int16 array}`.
- `LevelTied.forward(x, *cond)` and `enhance_full(model, x, device, gap=None)`.
- `train()` uses `tc["film"]` (bool) and `tc["film_lr"]`.
- Log column `film_dev`.
- Config section `train_film_noise` (YAML merge of `train_asr`, `film: true`, `film_lr`, `emb_dim`, own checkpoints/log/curves). Pilot runs pass `--run-dir`.
- [ ] Tests:
  - `test_train_with_film_logs_film_dev_and_resumes`: the tiny split now writes `_gap.flac`, and a tiny FiLM model is used. Epochs 0, 1, 2 are logged, `film_dev` at epoch 0 is 0, and at epoch 2 it is > 0.
  - `test_film_optimizer_has_two_lr_groups`.
  - `test_config_has_train_film_noise_section_inheriting_train_asr`.
- [ ] Fail, implement, pass, full suite, commit.

### Task 3: Scoring with gaps and mismatched donors
**Files:** Modify `scripts/baselines.py`, `configs/data.yaml` (`baselines.finetuned.demucs_film_noise[_mismatch]`, `baselines.mismatch_seed`, method colors); Test `tests/test_baselines.py`
**Interfaces:** `mismatch_donors(meta, seed) -> {id: donor_id}`. The FILM methods load `FiLMDemucs` and are called with the gap. The mismatch run writes `donors.csv`.
- [ ] Tests:
  - `test_mismatch_donors_differ_in_utt_and_are_deterministic`;
  - `test_film_method_loads_checkpoint_and_uses_gap`: a tiny checkpoint via monkeypatched `film_model`; the matched and mismatched outputs differ when γ ≠ 0.
- [ ] Fail, implement, pass, full suite, commit.

### Task 4: Pilot, full run, scoring, notes (operational)
- [ ] Pilot: 12 min, `--train-subset 500 --val-wer-n 50 --run-dir checkpoints/demucs_film_noise_pilot`, in tmux `film_pilot`. Check that the loss falls, memory fits, output level is stable, and `film_dev` grows.
- [ ] Full run: tmux `demucs_film_noise`, `--stop-at` = launch + 193 min.
- [ ] Score both methods, then `--compare` against raw, demucs_ft_wer and demucs_asr, plus `demucs_film_noise` vs `demucs_film_noise_mismatch`.
- [ ] Plot the curves, update the ablation table and final_notes, commit and push.
