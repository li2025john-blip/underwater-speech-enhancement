# Final report notes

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
