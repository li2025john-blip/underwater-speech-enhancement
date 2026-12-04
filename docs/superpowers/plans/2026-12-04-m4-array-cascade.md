# demucs_m4 / array baselines / cascade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans. Steps use checkbox syntax.

**Goal:** Score demucs_m4 and the array baselines, then train and score the cascade LoRA and P3b.
**Spec:** docs/superpowers/specs/2026-12-04-m4-array-cascade-design.md

## Global Constraints
- Plain Whisper settings unchanged. Test sets only for final scoring (the oracle selection is an
  explicitly labelled test-side upper bound).
- Nothing is written into `data/processed*`.

## Review Focus
- 4-channel input shape (T, 4) reaching the widened conv; output mono, same length (test).
- An oracle tie must be deterministic (lowest index) (test).
- DAS on 4 identical channels must return the input (test). On channels with a known integer lag
  and a phase rotation it must recover the h0 signal (test).

### Task 1: baselines.py demucs_m4 + raw_h{1,2,3} + delay_and_sum
- Tests:
  - `test_demucs_m4_feeds_all_four_channels`: a tiny widened model checkpoint, where channel 3
    matters.
  - `test_raw_hk_is_hydrophone_k`
  - `test_das_identical_channels_returns_input`
  - `test_das_recovers_lagged_phase_rotated_copies`
- Implement `delay_and_sum(x (T,4), fs, cfg) -> (T,)` in `src/enhance.py`. Commit.
### Task 2: scripts/oracle_hydrophone.py
- Test: `test_oracle_picks_fewest_errors_with_lowest_index_tie_and_copies_caches`.
- Implement `best_hydrophone(per_k: list of per-example dicts) -> {id: k}` and a CLI that writes
  the folder. Commit.
### Task 3 (operational): run steps 1–3, report; then steps 4–5 (enhance script + config section, bf16 probe).
