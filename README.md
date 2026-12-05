# Underwater speech reception with deep learning (CS230)

Can a speech recognizer understand voice sent through a real underwater acoustic channel? We build a
dataset by single-sideband (SSB) shifting clean LibriSpeech speech into the band of measured at-sea channels. Each
utterance is replayed through the channel with the `uwa-channels` library (time-varying multipath and Doppler, 4
hydrophones), mixed with the channel's own recorded noise model at a controlled in-band SNR, shifted back down to
audio and aligned with a chirp. A **frozen Whisper `small.en`** then transcribes the result, and the metric is
word error rate (WER). We compare signal-level enhancers (Wiener, Demucs, multi-hydrophone Demucs), array
processing (delay-and-sum, aligned Demucs), recognizer adaptation (LoRA adapters on Whisper) and learned array front
ends inside Whisper. The test sets are channels from the training families (later in time) and a held-out family
of channels.

## Repository layout

```
configs/data.yaml        every dataset, training and evaluation parameter (single source of truth)
src/                     library code
  ssb.py, channel.py, replay_chunked.py, preprocess.py   dataset generation (SSB, channel replay, noise, alignment)
  enhance.py             Wiener filter, delay-and-sum, per-utterance hydrophone alignment
  asr.py, metrics.py     frozen-Whisper transcription with the fixed settings; STOI, phase-compensated SI-SDR
  lora.py                LoRA adapters for openai-whisper
  array_frontend.py      learned array front ends inside Whisper (v1 and v2 = the in-Whisper array)
  asr_loss.py            ASR-aware (Whisper-encoder feature) loss for Demucs
  film.py, cbf_frontend.py   EXPERIMENTAL (appendix only): noise-gap FiLM Demucs; learned complex beamformer
  remote.py              HTTP range reads of remote HDF5 files (channel inventory without downloading)
scripts/                 core pipeline (run from the repository root)
  inventory_channels.py, download_channels.py, make_manifest.py, extend_train_manifest.py,
  make_dataset.py, check_dataset.py, dataset_summary.py          dataset (Steps 1-10)
  baselines.py, align_rx.py, reference_conditions.py, oracle_hydrophone.py   systems' audio outputs
  train_demucs.py, train_whisper_lora.py                          training
  evaluate.py                                                     the only scoring script
  report_tables.py, plot_report.py, hydrophone_diversity.py, asr_feature_gap.py   report tables, figure, analyses
scripts/runs/            one-off drivers that ran the reported experiments (see its README)
tests/                   pytest suite
manifests/               utterance lists per split (committed)
results/                 all reported numbers, tables, figures and notes (committed; no audio)
docs/                    design specs and plans per task; dev_notes.md (development history, machine roles)
data/ checkpoints/ logs/ git-ignored (data/ is usually a symlink to a large disk)
```

**Experimental modules.** `src/film.py` (noise-gap FiLM, `demucs_film_noise`), `src/cbf_frontend.py`
(`whisper_lora_cbf_2k`) and the fusion models (`whisper_lora_fusion_*`, config sections plus the `rx_das_m4a` input
mode in `evaluate.py`) are not in the report's main results. The report's appendix describes them, and they are
kept so those rows can be reproduced.

## Setup

Python 3.10.12 (Ubuntu 22.04) and an NVIDIA GPU. The reported runs used an RTX 5060 Laptop GPU (8 GB) and a Tesla T4
(16 GB).

```bash
python3.10 -m venv ~/cs230env && source ~/cs230env/bin/activate
pip install torch==2.14.1 torchaudio==2.11.1 --index-url https://download.pytorch.org/whl/cu130   # match your CUDA
pip install -r requirements.txt
python -m pytest -q                      # ~5 min; some tests skip without data or the dns64 weights
```

Exact versions are in `requirements.txt`. Blackwell GPUs need a PyTorch build for CUDA ≥ 12.8. Whisper `small.en`
and Demucs `dns64` weights download automatically on first use. Run everything from the repository root.

## Data

Put the data under `data/` (about 15 GB in total; a symlink to a larger disk works): `data/LibriSpeech`,
`data/channels`, `data/processed`. The paths are set in `configs/data.yaml` (`paths:`).

- **LibriSpeech** (Panayotov et al., 2015; CC BY 4.0), https://www.openslr.org/12. Download and unpack
  `train-clean-100`, `dev-clean` and `test-clean` so that `data/LibriSpeech/{train-clean-100,dev-clean,test-clean}/`
  exist (7 GB).
- **Underwater Acoustic Channel Repository 1.0** (Zenodo record 21287414, doi:10.5281/zenodo.21287414, CC BY 4.0;
  documentation at https://uwa-channels.github.io/). It provides the measured channels and noise models used by
  the `uwa-channels` library. Download only the files in use (5.4 GB of the ~28 GB record); each file is checked
  against the record's md5:

  ```bash
  python scripts/download_channels.py purple_3 purple_4 yellow_1 yellow_4 blue_1 blue_2 black \
      purple_noise_3 purple_noise_4 yellow_noise_1 yellow_noise_2 blue_noise black_noise \
      pink_1 pink_noise_1 pink_noise_2                                            # pink: post-freeze test set
  # optional, extra training runs (only for the 7k-utterance whisper_lora / enc_das_v2 rows):
  python scripts/download_channels.py purple_5 yellow_5 blue_3 purple_noise_5 yellow_noise_3 yellow_noise_4
  ```

Splits are by channel **family**. Training families are purple, yellow and blue. Black is held out
(`test_unseen`). Pink is a second held-out family, added after the results freeze (`test_unseen_pink`).
`results/channels.csv` lists every channel and why it is usable or not. Fixed definitions (clean target, in-band
SNR, SSB shift, Whisper settings) are documented in `CLAUDE.md` and `configs/data.yaml`.

## Reproducing the main results

Times are wall-clock on the laptop (24 CPU cores, RTX 5060 8 GB) unless noted. Generation is deterministic: each
example's seed is a SHA-256 of (base seed, split, utterance id). The committed manifests therefore reproduce the
dataset bit for bit (this was verified when the dataset was regenerated with chirps: `scripts/runs/verify_regenerated.py`).

### 1. Dataset (≈ 2 h CPU)

```bash
python scripts/inventory_channels.py                 # -> results/channels.csv (Step 1)
# manifests/ are committed; `python scripts/make_manifest.py` re-creates them from the seed
for s in test_seen test_unseen val; do python scripts/make_dataset.py --split $s --workers 6; done   # ~8 min each
python scripts/make_dataset.py --split train --limit 2000 --workers 6   # ~1.5 h; the original 2000 used by all "_2k" models
ln -s processed data/processed_v2                     # same examples (processed_v2 = processed + chirps + extra train)
python scripts/make_dataset.py --split test_unseen_pink --workers 6 --out data/processed_v2   # post-freeze pink set
python scripts/check_dataset.py all                   # QA (Step 10) -> results/qa_*
python scripts/dataset_summary.py                     # -> results/dataset_summary.csv
```

`manifests/train.csv` also holds the 5138 extra training utterances (rows after the first 2000). Generate them
(`make_dataset.py --split train --out data/processed_v2`, about 5 h, extra runs required) only for the
7k-utterance rows (`whisper_lora`, `whisper_lora_enc_das_v2`). If you do, keep `data/processed` and
`data/processed_v2` as separate directories rather than the symlink above.

### 2. Front-end audio for training and testing

```bash
# delay-and-sum (DAS) of the 4 hydrophones: test sets -> results/outputs/, train/val -> data/scratch/das/
python scripts/baselines.py --method delay_and_sum
python scripts/baselines.py --method delay_and_sum --splits val train --data data/processed --outputs data/scratch/das
python scripts/baselines.py --method raw              # hydrophone 0, unchanged (reference row)
```

### 3. Training the adapters and the three main systems

The configured `training_cutoff` (`whisper_lora.training_cutoff` in `configs/data.yaml`) was the project deadline,
and `train_whisper_lora.py` refuses to start after it. When reproducing, add
`--set 'training_cutoff=2099-12-31 23:59'` to every training command below (this changes nothing else).
Each run first checks fairness: at initialization the adapted model must reproduce the plain-Whisper WER on the
same input. Seeds 231/232 were trained with `--set seed=231 --set checkpoints=checkpoints/<section>_s2` (and 232, `_s3`).

```bash
C=(--set 'training_cutoff=2099-12-31 23:59')
# Adapter (h0): encoder + decoder LoRA on raw hydrophone 0, original 2000 utterances. ~20 min
python scripts/train_whisper_lora.py --section whisper_lora_2k "${C[@]}"

# (a) DAS + adapter: encoder-only LoRA (r 16) trained on DAS audio. ~20 min per seed (RTX 5060).
python scripts/train_whisper_lora.py --section whisper_lora_enc_das_2k --fairness "${C[@]}"
python scripts/train_whisper_lora.py --section whisper_lora_enc_das_2k "${C[@]}"

# (b) Aligned Demucs + adapter. First Demucs (dns64) with all 4 hydrophones, ASR-aware loss (3.2 h, 112 epochs):
python scripts/train_demucs.py --section train_m4
python scripts/baselines.py --method demucs_m4_aligned                                   # test sets (channels aligned to h0)
python scripts/baselines.py --method demucs_m4_aligned --splits val train --data data/processed --outputs data/scratch/m4a
#     then encoder + decoder LoRA trained on its outputs (~15-20 min; seed 230 trained on the T4)
python scripts/train_whisper_lora.py --section whisper_lora_cascade_m4a_2k "${C[@]}"

# (c) In-Whisper array: learned front end over the 4 hydrophone log-mels + the DAS log-mel, encoder LoRA. ~20 min per seed
python scripts/train_whisper_lora.py --section whisper_lora_array_v2_2k --fairness "${C[@]}"
python scripts/train_whisper_lora.py --section whisper_lora_array_v2_2k "${C[@]}"
python scripts/train_whisper_lora.py --section whisper_lora_array_v2_2k --controls "${C[@]}"   # val controls
```

Checkpoints are written to `checkpoints/<section>/` (`best_wer.pt` is chosen by val WER on all 200 val utterances;
the test sets are never read during training). `evaluate.py` finds each recognizer through `evaluation.recognizers`
in the config. Every other row of the ablation has its own section in `configs/data.yaml`.

### 4. Evaluation (test sets only through `scripts/evaluate.py`)

```bash
python scripts/evaluate.py --method raw
python scripts/evaluate.py --method delay_and_sum
python scripts/evaluate.py --method whisper_lora_2k --audio-from raw --recognizer whisper_lora_2k
python scripts/evaluate.py --method delay_and_sum+whisper_lora_enc_das_2k \
    --audio-from delay_and_sum --recognizer whisper_lora_enc_das_2k
python scripts/evaluate.py --method demucs_m4_aligned+whisper_lora_cascade_m4a_2k \
    --audio-from demucs_m4_aligned --recognizer whisper_lora_cascade_m4a_2k
python scripts/evaluate.py --method whisper_lora_array_v2_2k --audio-from rx_das --recognizer whisper_lora_array_v2_2k
python scripts/evaluate.py --compare delay_and_sum+whisper_lora_enc_das_2k whisper_lora_array_v2_2k   # paired bootstrap
```

Each call scores test_seen and test_unseen (800 examples each). It caches
transcripts under `results/outputs/<method>/` and replaces that method's rows in `results/results.csv`.
WER is corpus-level per split × SNR (× family), with 95% bootstrap CIs over utterances. STOI and
phase-compensated SI-SDR are also reported. `--audio-from rx_das` feeds the array recognizer the 4 hydrophones plus
the DAS output as a 5th channel. Seed repeats are scored as `<method>_s2`/`_s3` with the matching recognizer key.
For the post-freeze pink set add `--data data/processed_v2 --splits test_unseen_pink --results results/post_freeze/results.csv`.

### 5. Report table and figure (seconds, CPU)

```bash
python scripts/report_tables.py   # results/final_table.{csv,md}, results/ablation_table.{csv,md} (seed repeats pooled)
python scripts/plot_report.py     # results/wer_vs_snr_report.png
python scripts/plot_report_bars.py   # the report's bar figure: results/report_figures/fig_wer_bars.{pdf,png}
```

The first two read only `results/results.csv`, so they reproduce the committed tables from the committed results without any
data or GPU. `plot_report_bars.py` also reads `results/post_freeze/results.csv` (pink split, array_v2 seeds 231/232),
averages the seeds of each multi-seed system (error bars = SD across seeds) and plots test WER at 0 and 10 dB; it writes
only the new figure (`--out` changes the path).

## Report system names → method names

| report name | method in `results.csv` | trained section / checkpoint |
|---|---|---|
| Raw (h0) → Whisper | `raw` | plain Whisper `small.en` |
| Delay-and-sum → Whisper | `delay_and_sum` | plain Whisper |
| Aligned Demucs → Whisper | `demucs_m4_aligned` | `train_m4` → `checkpoints/demucs_m4/best_wer.pt` |
| Adapter (h0) | `whisper_lora_2k` (on raw h0) | `whisper_lora_2k` (encoder + decoder LoRA) |
| DAS + adapter | `delay_and_sum+whisper_lora_enc_das_2k` | `whisper_lora_enc_das_2k` (3 seeds) |
| Aligned Demucs + adapter | `demucs_m4_aligned+whisper_lora_cascade_m4a_2k` | `train_m4`, then `whisper_lora_cascade_m4a_2k` (3 seeds) |
| In-Whisper array | `whisper_lora_array_v2_2k` | `whisper_lora_array_v2_2k` (seed 230 frozen; seeds 231/232 post-freeze) |
| not in the report (diagnostic baseline) | `best_single_hydrophone` | oracle upper bound, selected on test references (`oracle_hydrophone.py`) |

`a+b` means audio from method `a`, recognized by the LoRA recognizer `b`. Suffixes `_h0copy`, `_dascopy`, `_das123`,
`_feoff`, `_winit`, `_mismatch` and `_demucs2das` mark evaluation-only controls. `results/ablation_table.md` lists
every row with a one-line description.

## Post-freeze results

The results were frozen on 2026-12-04 at 11:45 PT. Everything in `results/post_freeze/` was produced afterwards
as an exploratory analysis, and no frozen file was changed. That covers the second held-out test set
`test_unseen_pink`, the in-Whisper array seeds 231/232 and the hydrophone-diversity analysis. Report pink and those
seeds as a separate, post-freeze section (`results/post_freeze/post_freeze_summary.md`).

## Further documentation

- `results/final_notes.md`: what ran for each task, its configuration, results, fallbacks and deviations.
- `results/final_table.md`, `results/ablation_table.md`: all test WERs. The `compare_*.csv` files hold paired bootstraps.
- `CLAUDE.md`: fixed definitions and the dataset pipeline (Steps 0–11).
- `docs/superpowers/specs/`, `docs/superpowers/plans/`: design and plan per task.
- `docs/dev_notes.md`: development history, hardware and the two-machine workflow.
