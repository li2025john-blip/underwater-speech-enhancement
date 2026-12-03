# CLAUDE.md — Underwater Speech Enhancement (CS230 project)

## Project in one paragraph

We study deep-learning reception of underwater voice. Clean speech (LibriSpeech) is
single-sideband (SSB) shifted into the band of a measured at-sea acoustic channel, replayed
through that channel with the `uwa-channels` library (time-varying multipath + Doppler, M
hydrophones), corrupted with the channel's own noise model, shifted back down, and aligned
with the clean speech. A neural enhancer (Demucs, later a WaveNet-style CNN) maps the distorted
audio back to clean speech, and a **frozen** Whisper model transcribes it; the headline metric is
word error rate (WER). **Current task: build the processed dataset (Steps 0–11 below). No model
training yet.**

## Environment

- Machine: Windows laptop, WSL2 Ubuntu 22.04 (stored on the D: drive), NVIDIA RTX 5060 Laptop
  GPU, 8 GB VRAM, CUDA 13.x driver. Blackwell GPU: requires a PyTorch build for CUDA ≥ 12.8.
- Python venv: `~/cs230env` (activate with `source ~/cs230env/bin/activate`).
- Key packages: torch, torchaudio, uwa-channels, openai-whisper, jiwer, pystoi, soundfile,
  scipy, numpy, h5py, matplotlib, pyyaml.
- Always work under `~/` (Linux filesystem), never `/mnt/c/...`.

## Repository layout

```
configs/data.yaml               # ALL dataset parameters (single source of truth)
src/ssb.py                      # SSB shift up / shift down
src/channel.py                  # channel loading, replay, noise generation + SNR scaling
src/preprocess.py               # band-limit, normalize, chirp, alignment
scripts/inventory_channels.py   # Step 1
scripts/make_manifest.py        # Step 2
scripts/make_dataset.py         # Steps 3–9
scripts/check_dataset.py        # Step 10 (QA)
manifests/                      # small CSVs, committed
results/                        # small tables and figures, committed
data -> ~/data                  # symlink, git-ignored
```

Data locations (never committed):
- Raw speech: `data/LibriSpeech/{train-clean-100,dev-clean,test-clean}/`
- Channel and noise files: `data/channels/`
- Processed output: `data/processed/{split}/`

## Conventions (follow these in all code)

- Every parameter lives in `configs/data.yaml`; scripts read it. No magic numbers in code.
- Fixed random seeds; generation must be reproducible from config + manifests.
- Per-example seed = stable hash (SHA-256) of `(base_seed, split, utterance_id)` — never
  list position or Python's `hash()`, and no SNR in the key (2026-11-10): on test splits every
  grid SNR of an utterance shares the channel, run, start, noise file and noise realization `w`;
  only `alpha` differs. Our own choices (family, run, start, noise file, then the train/val SNR)
  use `np.random.default_rng(seed)`; NumPy's global seed is set from the same seed immediately
  before `replay()` / `noisegen()` only for the library's internal draws. Record seed and every
  choice in metadata.
- Audio on disk: 16-bit FLAC (`soundfile.write(..., subtype="PCM_16")`).
- Never modify raw LibriSpeech or channel files. Never commit audio, `.mat` files, or checkpoints.
- Do not guess the `uwa-channels` file format or function signatures. Inspect channel files with
  `h5py` (print keys) and check the library docs (https://uwa-channels.github.io/docs/) before
  writing code that depends on them. Documented usage pattern:
  `y = replay(x, fs, array_index, channel)`, `w = noisegen(y.shape, fs, array_index, noise)`,
  where `channel`/`noise` are opened with `h5py.File(...)`.
- A signal passed to `replay()` must lie inside the channel's valid band; assert this.
- Small, testable functions; write a quick unit check for each (e.g., SSB loopback).
- Commit after each working step with a descriptive message.

## Fixed definitions (do not change without asking)

- **Clean target** = LibriSpeech audio band-limited to 300–3400 Hz and RMS-normalized
  (−30 dBFS; changed from −25 on 2026-11-09 because −25 clipped 5.5% of utterances in
  16-bit FLAC, max crest factor 29.2 dB). It is NOT the original full-band audio.
- **SNR** (in-band; changed 2026-11-09) = mean speech power / mean noise power, both measured on
  the received passband signal *after band-passing it to* `f_shift + [300, 3400]` Hz, over the
  speech region only (not chirp or gap), each averaged across the M hydrophones, before
  downconversion. (The full-band definition counted noise the Step 7 low-pass removes: 2.7–6.8 dB
  depending on family.)
- **SSB shift**: `f_shift = fc − (300 + 3400)/2 = fc − 1850 Hz`, so speech occupies
  `f_shift + [300, 3400]` Hz, centered on the channel carrier `fc`. Use the same `f_shift`
  and carrier phase for all M hydrophones.
- **Whisper evaluation settings** (identical for every method): model `small.en`,
  `temperature=0`, `language="en"`, `condition_on_previous_text=False`; normalize both
  reference and hypothesis with `whisper.normalizers.EnglishTextNormalizer` before `jiwer.wer`.

## The pipeline: Steps 0–11

### Step 0 — Scaffolding
Create the layout above and `configs/data.yaml` with: band edges (300, 3400), target RMS,
chirp (300→3400 Hz linear, 0.5 s) and gap (0.25 s), utterance duration bounds (3–12 s),
split sizes, SNR range for train/val (uniform −5..30 dB), test SNR grid (0, 5, 10, 20 dB;
changed from −5, 0, 10, 20 on 2026-11-10 because raw WER saturated at ≥93% for every family at
−5 dB in A4),
M = 4, hydrophones = first 4 consecutive elements (indices 0–3) of every array,
train/held-out **families** (train: purple, yellow, blue; held-out: black, pink — blue must stay
in training as the only usable mobile/Doppler family), runs in use per family, channel time split
for training families (train/val: first 70% of each run's duration; test_seen: last 30%;
held-out families use the whole duration), seed.

### Step 1 — Channel inventory (assumptions A1, A2)
`scripts/inventory_channels.py`: for every file in `data/channels/`, record carrier `fc`,
bandwidth `B` (valid band `fc ± B/2`), sample rate, number of hydrophones, duration,
static/mobile → `results/channels.csv`. Mark channels usable if `B ≥ ~3.6 kHz` and
hydrophones ≥ M. Print a summary. **Stop and report to the user** which channels qualify;
the user chooses training vs held-out channels (and M, if fewer than 4 hydrophones qualify).

### Step 2 — Utterance manifests
`scripts/make_manifest.py`: parse `*.trans.txt`, get durations via `soundfile.info`, keep
3–12 s, sample with the fixed seed: train 2000 (train-clean-100), val 200 (dev-clean),
test 200 (test-clean). Write `manifests/{split}.csv` with
`id, path, transcript, speaker, duration`. Official LibriSpeech splits are speaker-disjoint.

### Step 3 — Clean target
Load 16 kHz audio → zero-phase band-pass 300–3400 Hz (`scipy.signal.butter` +
`sosfiltfilt`) → RMS-normalize. This is the saved clean target.

### Step 4 — Chirp and gap
One fixed chirp (save `chirp.npy`), followed by 0.25 s silence, then speech. The gap doubles as
a noise-only segment for the Wiener baseline.

### Step 5 — Shift up
Compute `f_shift`; resample (`resample_poly`) to a fixed passband rate of 48 kHz
(`ssb.fs_passband_hz`, = 3 × 16 kHz) for every channel, asserting it exceeds `2·(f_shift + 3400)`.
`replay()` takes a real passband signal at any `fs` and resamples to `fs_delay` internally, so the
passband rate is ours to choose; `fs_delay` itself is a baseband rate and too low for passband.
Any channel with `fc + 1550 Hz > 24 kHz` would need a higher rate (the Nyquist check enforces this).
SSB up: `real(hilbert(x) · exp(2jπ f_shift t))`. Assert/plot once that the spectrum lies inside the
channel band.

### Step 6 — Replay and noise
Choose the channel by sampling a family uniformly, then a run uniformly within that family
(seeded), so families with many runs don't dominate. Families: train/val/test_seen use the training
families; test_unseen uses the held-out families (milestone: black only; add pink once downloaded).
Use hydrophones 0–3. Choose a start time so that the **entire** replay (chirp + gap + speech + max
delay spread) fits inside the split's window: train/val in the first 70% of the run, test_seen in
the last 30%, test_unseen anywhere in the run. Pass `start` (in samples at `params.fs_delay`)
explicitly to `replay()`, which otherwise picks a random start. `noisegen()` with the same
`array_index`, using a noise file chosen uniformly at random (seeded) from that run's
`noise_files` in `results/channels.csv`; record the chosen file. Scale noise:
`alpha = sqrt(Ps / (Pn · 10^(snr/10)))`, `r = y + alpha·w`. Train/val: random SNR; test: every
utterance at each grid SNR.
`Ps`, `Pn` follow the in-band SNR definition above. After Steps 7–8 work, rerun the A4 difficulty
check (10.6); if raw WER is near 100% at −5 dB for every family, propose a shifted test SNR grid to
the user rather than changing it silently.

### Step 7 — Shift down
Per hydrophone: band-pass `r` (zero-phase) to `f_shift + [0, 3800]` Hz → `real(hilbert(r) ·
exp(−2jπ f_shift t))` → resample 48 → 16 kHz. The ~3.8 kHz low-pass is applied one-sided *before*
the shift: low-passing after `real()` does not work, because channel noise below `f_shift` lands
at negative frequencies after the shift and `real()` mirrors it into the speech band (measured
1.2–3.5 dB SNR loss with the post-shift low-pass).

### Step 8 — Align
Cross-correlate hydrophone 1 with the chirp; speech start = peak + chirp + gap; crop all M
channels identically to the clean-target length. Log the normalized correlation peak; flag
examples below a threshold as alignment failures.

### Step 9 — Save
`data/processed/{split}/{id}_rx.flac` (M channels), `{id}_clean.flac` (1 channel),
`metadata.csv` with: id, transcript, channel, noise file, hydrophones, start time, SNR
(requested and measured), f_shift, alignment lag, correlation peak, failure flag, seed.
Splits: `train`, `val` (training families, first 70% of time; dev-clean speakers),
`test_seen` (training families, last 30% of time), `test_unseen` (held-out families, whole
duration). Generate test sets first.

### Step 10 — QA (`scripts/check_dataset.py`); write outputs to `results/`
1. SSB loopback with no channel: WER(original), WER(band-limited), WER(looped back) on 50
   dev-clean utterances; waveform error. Looped back must ≈ band-limited (A3).
2. Noise-free replay: save 3 examples for listening.
3. Measured vs requested SNR (table/plot).
4. Alignment: histogram of lags and correlation peaks; failure rate.
5. Figure: spectrograms of clean / received / aligned for one example.
6. Raw → Whisper WER on 50 examples at each test SNR (A4; expect roughly 10–90%).
7. Seconds per generated example (A5); report projected time for the full set.

### Step 11 — Commit
Commit code, config, manifests, `results/channels.csv`, QA figures and tables. No audio.

## Order of work

Step 0 → Step 1 (stop for user decision) → Step 2 → SSB loopback (10.1) → one example through
Steps 3–8 with plots → QA 10.2–10.7 on ~50 examples → full generation (test sets first, then
val, then train) → Step 11.

## Ask the user before

- choosing training vs held-out channels or changing M;
- changing any fixed definition above;
- deleting or overwriting anything under `data/`;
- installing system packages or changing the PyTorch version.

## Training notes (for later; not implemented yet)

- Carrier phase drift: in the measured channels the carrier phase wanders 100–300° per 250 ms
  (residual Doppler / phase tracking). Raw SI-SDR of the received audio is about −20 dB even at
  20 dB SNR and in noise-free replay, although STOI is 0.87–0.98 and the speech sounds intact.
  A waveform loss would penalize phase the ear and Whisper cannot hear.
- Enhancer signal loss: magnitude-only multi-resolution STFT loss, with no (or a very small)
  waveform L1 term, plus the ASR-aware loss.
- RMS-normalized loss: per example, the enhancer output and the clean target are each scaled to
  unit RMS (`x / (sqrt(mean(x²)) + 1e-7)`, over the training crop) before the multi-resolution
  STFT magnitude loss. Why: the received level differs from the clean target's by the channel
  gain, the SNR (noise adds power) and the per-example `rx_gain` peak guard, none of which the
  model can infer. Without the normalization the loss would also penalize level, which no metric
  measures (WER, STOI and SI-SDR are all scale-invariant).
- Report WER, STOI, and phase-compensated segmental SI-SDR (best carrier phase per segment)
  instead of plain SI-SDR.

## Context

- CS230 milestone due soon; priority is a correct, verified dataset plus baseline WER
  (raw, Wiener, zero-shot Demucs), not scale. Prefer smaller sizes over unverified data.
- Milestone must report: channel table, split sizes, preprocessing chain, QA results, and any
  assumption that failed.

## Current task: CS230 milestone (due tonight, 11:59 PM PT)

Data generation (Steps 0–11) is complete. Today's goal: baseline results and a first fine-tuned
model on the held-out test sets. The user writes the report; your job is the experiments.
Priority order: Block 1 → Block 2 → Block 3. A complete baseline table (Blocks 1–2) is the
must-have; Block 3 is a should-have. Ask before anything expected to take more than 2 hours.

### Block 1 — Status check and the shared evaluation script

1. Report for the user: example counts per split (train, val, test_seen, test_unseen), total
   audio hours per split, utterances per family per split, and the number of flagged examples.
   Write these to `results/dataset_summary.csv`.
2. Build `scripts/evaluate.py`. **Every method is scored only through this script.**
   - **Inputs:** a method folder `results/outputs/{method}/{split}/{id}.flac` (one-channel,
     16 kHz, one file per test example, named by example id) and the split's `metadata.csv`
     (reference transcript, family, SNR, clean-target path).
   - **WER:** Whisper with the fixed settings from "Fixed definitions" (`small.en`,
     `temperature=0`, `language="en"`, `condition_on_previous_text=False`); normalize reference
     and hypothesis with `whisper.normalizers.EnglishTextNormalizer`; count errors with `jiwer`.
     Report **corpus-level** WER per group (total errors / total reference words), not the mean
     of per-utterance WERs.
   - **Cache hypotheses** to `results/outputs/{method}/{split}/transcripts.csv`; reuse them on
     reruns unless `--force` is given.
   - **STOI** (pystoi) against the clean target, 16 kHz.
   - **Phase-compensated segmental SI-SDR:** split into 250 ms segments; in each segment, rotate
     the processed segment's analytic signal by the single phase that best matches the clean
     segment; compute SI-SDR on the reassembled, phase-corrected signal. Name the column
     `si_sdr_pc`. Do not report plain SI-SDR as a headline metric (carrier phase drift; see
     Training notes).
   - **Groups:** split × family × SNR, plus split × SNR with families combined
     (`family = all`).
   - **Bootstrap:** 1000 resamples of utterances (not words) with replacement, fixed seed, 95%
     percentile intervals for WER. Add `--compare A B` for a **paired** bootstrap (same resample
     indices for both methods) reporting the WER difference and its 95% CI.
   - **Outputs:** append or overwrite rows in `results/results.csv` with columns
     `method, split, family, snr_db, n_utts, n_words, wer, wer_ci_lo, wer_ci_hi, stoi, si_sdr_pc`;
     save `results/wer_vs_snr.png` (x: SNR, y: WER, one line per method, CI bands; separate
     panels for test_seen and test_unseen).
   - Test it on the QA batch first; check that raw WER matches the A4 numbers.

### Block 2 — Baselines (hydrophone 0, both test sets, test SNR grid [0, 5, 10, 20] dB)

Each method writes its outputs in the folder layout above, then is scored with `evaluate.py`.

1. `raw`: hydrophone 0 of each `_rx.flac`, unchanged.
2. `wiener`: STFT Wiener filter (state STFT size, hop and spectral floor in the config); noise
   PSD estimated from the example's saved `_gap.flac` (hydrophone 0).
3. `demucs_zeroshot`: the released `dns64` model from `facebookresearch/denoiser`, no training.
   Check its expected sample rate (16 kHz) and that output length equals input length.

Then report the baseline table (split × SNR, families combined) to the user.

### Block 3 — Fine-tune Demucs (`demucs_finetuned`)

- **Model:** `dns64` pretrained weights; **full fine-tuning** (all parameters trainable).
  Print the trainable parameter count at startup.
- **Data:** train split only, hydrophone 0 → clean target. Random 4 s crops at the **same**
  offset in `_rx` and `_clean`; zero-pad utterances shorter than 4 s. New random crops every
  epoch. Validation uses fixed crops (fixed seed) so the loss is comparable across epochs.
- **Batch size:** start at 8; increase while it fits in 8 GB, keeping headroom.
- **Loss:** multi-resolution STFT **magnitude** loss only (spectral convergence + L1 of log
  magnitude, summed over FFT sizes 512/1024/2048 with hops 128/256/512 and Hann windows of the
  same sizes). **No waveform term.** **RMS normalization (approved 2026-11-10):** before the
  loss, each example's output and its target are separately scaled to unit RMS over the 4 s crop
  (zero padding included), `x / (sqrt(mean(x²)) + 1e-7)`, so the loss compares spectral shape,
  not level. The same normalization is used for the val loss. (`train.loss_rms_normalize`)
- **Optimizer:** Adam, lr 1e-4. Mixed precision (`torch.autocast`).
- **Each epoch:** log train and val loss to `results/train_log.csv`; save `latest.pt` and
  `best.pt` (lowest val loss) under `checkpoints/demucs_finetuned/` (git-ignored). Every
  2 epochs, compute WER on a fixed 50-utterance val subset and log it.
- **Resume** from `latest.pt` if interrupted.
- **Time budget:** stop training by 5 PM; then run `best.pt` over test_seen and test_unseen and
  score it with `evaluate.py`. Save `results/train_curves.png` (train/val loss, val WER).
- **Fallback (report to the user; don't keep tuning):** training crashes and can't be fixed
  quickly; losses not decreasing after the first few epochs; or val WER worse than
  `demucs_zeroshot`. Check alignment of training pairs first if the loss doesn't decrease.

### Rules for today

- Test sets are used **only** for final scoring, never for training, model selection or tuning.
- Commit after each working step; commit `results/` CSVs and figures (not audio, not checkpoints).
- Out of scope today (remaining work): ASR-aware loss, multi-hydrophone input, WaveNet-style
  model, chirp/oracle equalizers, LoRA-fine-tuned Whisper, pink channels, larger training set,
  frozen-encoder ablation.

### Deliverables for the report (in `results/`)

`dataset_summary.csv`, `results.csv`, `wer_vs_snr.png`, `train_log.csv`, `train_curves.png`,
and a short `results/milestone_notes.md` summarizing what ran, final numbers and any surprises.


## Machines (two Claude Code sessions run in parallel)

Run `hostname` at the start of every session to determine your role.

### Laptop (hostname `JohnHappy`, WSL, RTX 5060 8 GB, 24 cores) — data generation
- Owns: dataset generation code (`scripts/make_dataset.py`, `src/` generation modules) and
  `data/processed/`.
- Runs the P0 data tasks below, in order.
- After each completed batch: `rsync -av --partial ~/data/processed/ aws:~/data/processed/`,
  then report the batch to the user.
- Never runs `scripts/evaluate.py` and never writes `results/results.csv`.
- Its GPU may run a training job only if the user explicitly assigns one.
- Runs every generation job longer than 10 minutes inside a named tmux session
  (`tmux new -d -s <job_name>`), logging to `logs/<job_name>.log`, so jobs survive VS Code
  closing or the session ending. Generation must resume cleanly if restarted (skip examples
  already recorded).

### AWS (hostname `ip-172-31-44-25`, Tesla T4 16 GB, 4 vCPUs) — training and scoring
- Owns: training code, `checkpoints/`, `logs/`, and `results/`.
- The only machine that runs `scripts/evaluate.py` or writes `results/results.csv`.
- Launches every run longer than 10 minutes inside a named tmux session
  (`tmux new -d -s <run_name>`), logging to `logs/<run_name>.log`, so runs survive disconnects.

### Both
- `git pull` before starting work; commit and push only files you own, with clear messages.
- If a task requires editing a file the other machine owns, stop and ask the user.
- Never delete or overwrite anything under `data/` without asking the user.

---

## Current task: final report

The milestone is complete (archived in `docs/milestone_plan.md`). Goal now: implement and
evaluate the remaining work from the milestone report, then deliver results for the final
report. Fill in the dates below before starting.

- Start: `2026-12-02 19:45 PT` (= 2026-12-03 03:45 UTC; the AWS clock is UTC)
- **Training cutoff: `2026-12-04 07:45 PT` (= 15:45 UTC).** No new training run starts after this; runs still going
  are stopped at the cutoff and their best checkpoint is scored.
- **Results freeze: `2026-12-04 11:45 PT` (= 19:45 UTC).** All scoring, tables and figures done.
- Final report due: `TBD (not yet given)`.

### How to prioritize (read before every decision)

1. **Work strictly in priority order: P0 → P1 → P2 → P3.** Never start a lower-priority GPU task
   while a higher-priority one is unfinished, unless the higher one is blocked (e.g. waiting for
   data). When blocked, take the highest-priority unblocked task.
2. **The GPU must never sit idle.** While a run trains, implement and test the next task's code
   so it is ready to launch the moment the GPU frees up.
3. **Pilot before every long run:** run 10–15 minutes on a small subset first. Check that the
   loss decreases, memory fits, the output level is stable, and nothing crashes. Only then
   launch the full run.
4. **Fail fast:** if a task's pilot fails twice, or a full run meets a fallback condition below,
   stop that task, record why in `results/final_notes.md`, and move to the next priority. Do not
   spend more time tuning than specified.
5. **Cumulative ablations, not every combination:** each new component is added on top of the
   best configuration so far, giving one row per step in the ablation table.
6. **Finished beats ambitious:** a fully scored, clearly explained result outranks an
   unfinished better idea. P2–P3 are dropped first if time runs short.

### Priority table

| Priority | Task | Machine | Needs | Budget |
|---|---|---|---|---|
| **P0** | Regenerate val + test sets + existing train **with chirps saved** | Laptop | — | ~4.5 h CPU |
| **P1a** | **ASR-aware loss** | AWS | existing data | ≤ 5 h GPU |
| **P1b** | **Noise-gap FiLM conditioning** + mismatched-probe control | AWS | existing data | ≤ 4 h GPU |
| **P2a** | **LoRA-adapted Whisper** (recognizer adaptation) | AWS | existing data | ≤ 4 h GPU |
| **P2b** | **Chirp + noise FiLM conditioning** | AWS | P0 chirp data | ≤ 4 h GPU |
| **P0+** | New training utterances, batches of 2000 (target +6000) | Laptop | after P0 | ~7 h CPU |
| **P3a** | All $M=4$ hydrophones as input | AWS | existing data | ≤ 3 h GPU |
| **P3b** | Retrain best config on the larger training set | AWS | P0+ data | ≤ 4 h GPU |

On AWS, the expected order is P1a → P1b → P2a → P2b → P3a → P3b. On the laptop: P0 → P0+.

---

### P0 — Regenerate with chirps saved (laptop)

- Modify Step 9 to also save the received chirp segment, all M hydrophones, as
  `{id}_chirp.flac` (16 kHz, same alignment as `_rx`). Everything else unchanged.
- **Regenerated `_rx`, `_gap` and `_clean` must be bit-identical to the current files** (same
  seeds and code path). Verify on every regenerated example; if anything differs, stop and
  report: the milestone baselines depend on these files.
- Order: `test_seen`, `test_unseen`, `val`, then the existing 2000 `train`. Write to a new
  directory (`data/processed_v2/`) and switch only after verification passes.
- rsync each split to AWS as soon as it is verified.

### P0+ — More training data (laptop, after P0)

- First count train-clean-100 utterances in 3–12 s not already used; report the count.
- Generate new training utterances in **batches of 2000** (target +6000, fewer if not enough
  qualify), same splits, windows and sampling rules, chirps saved. Append to the train manifest
  with new seeds; never change existing examples.
- rsync and report after each batch, so AWS can snapshot whatever exists.
- Optional, only if the user approves: one or two additional runs per training family
  (more channel diversity). Never add runs from held-out families to training.

### P1a — ASR-aware loss (AWS)

- Loss: $\mathcal{L}_{\text{ASR}} + \lambda\,\mathcal{L}_{\text{STFT}}$, where
  $\mathcal{L}_{\text{ASR}} = \lVert E(\hat y) - E(y) \rVert_2^2$ on **frozen** Whisper
  `small.en` encoder features (same model as the evaluator), computed through a
  **differentiable** log-mel front end. $\mathcal{L}_{\text{STFT}}$ is the existing
  RMS-normalized multi-resolution magnitude loss. Keep the level tie.
- Whisper's encoder expects 30 s inputs: document how crops are handled (padding, or slicing
  positional embeddings), and check that features on a short crop match the full-length pass on
  the same region within a stated tolerance.
- Initialize from `dns64` (clean comparison with the existing fine-tuned baseline), lr 1e-5,
  batch size as large as fits.
- Pilot: two values of $\lambda$ (e.g. 0.1 and 1), ~15 min each; pick by val WER on the fixed
  50-utterance subset. Then one full run.
- Checkpoints by val loss and by val WER (all 200), as in Block 3.
- **Fallback:** val WER not below the existing fine-tuned baseline (38.2%) after 2 h → stop,
  score the best checkpoint anyway, record the result.

### P1b — Noise-gap FiLM conditioning (AWS)

- Noise encoder: small 1-D CNN on the saved `_gap` (hydrophone 0) → embedding $z$ (e.g. 64-d).
- FiLM after each Demucs encoder layer: $h' = \gamma(z) \odot h + \beta(z)$, with
  $\gamma, \beta$ from linear layers **initialized to $\gamma = 1$, $\beta = 0$**, so training
  starts exactly at the unconditioned model.
- Loss and initialization: the best configuration from P1a (ASR-aware if it helped, otherwise
  STFT only). Print the extra parameter count.
- **Mismatched-probe control (evaluation only, no retraining):** score the same model with each
  example's gap replaced by the gap from a different, randomly chosen example (fixed seed).
  Report both. If the gain disappears with mismatched gaps, the model uses the information.

### P2a — LoRA-adapted Whisper (AWS)

- Adapt Whisper `small.en` with LoRA on the raw training inputs (hydrophone 0) and their
  LibriSpeech transcripts. No enhancer.
- **Fairness check, required before training:** with the adapter disabled, the pipeline must
  reproduce the existing `raw` WER within 0.5 points on both test sets, using the same decoding
  settings and normalizer. If a different Whisper implementation is needed, rescore `raw` with
  it and report both.
- Choose the checkpoint by val WER. Score through `evaluate.py` (extended to take a recognizer
  option) and add rows to `results.csv`.

### P2b — Chirp + noise FiLM conditioning (AWS, needs P0 data)

- Add a chirp encoder (input: the received `_chirp`, hydrophone 0) whose embedding is
  concatenated with the noise embedding before the FiLM layers. Same initialization rules.
- Same mismatched-probe control, separately for chirp, gap, and both.

### P3a — All M=4 hydrophones (AWS)

- Widen Demucs's first convolution to 4 input channels; initialize by copying the pretrained
  weights to each channel and dividing by 4. Best configuration so far otherwise.
- Compare with hydrophone 0 only, best single hydrophone (oracle), and delay-and-sum.

### P3b — Larger training set (AWS, needs P0+)

- Retrain the best configuration on all available training data. Report how many utterances
  were used.

---

### Evaluation rules (unchanged from the milestone, AWS only)

- Every finished model is scored with `scripts/evaluate.py` on both test sets; nothing touches
  the test sets before that.
- Add paired comparisons against `raw` and against `demucs_ft_wer` for every new method.
- Method names in `results.csv`: `demucs_asr`, `demucs_film_noise`, `demucs_film_noise_mismatch`,
  `whisper_lora`, `demucs_film_chirp_noise`, `demucs_film_*_mismatch`, `demucs_m4`,
  `demucs_best_large`.
- Keep `results/wer_vs_snr.png` updated, and produce `results/wer_vs_snr_report.png` with only
  raw, the best enhancer, and `whisper_lora` (distinct markers, x-offset, CI error bars).

### Deliverables for the final report (in `results/`)

- `results.csv` and all `compare_*.csv` files.
- `ablation_table.csv`: one row per cumulative step (baseline fine-tune → + ASR loss → + noise
  FiLM → + chirp FiLM → + M=4 → + more data), WER at each SNR on both test sets.
- `train_curves_<run>.png` for every full run.
- `final_notes.md`: for each task, what ran, its configuration, results, fallbacks triggered,
  deviations from this spec, and anything surprising.

### Ask the user before

- deleting or overwriting anything under `data/`;
- changing any fixed definition or the test sets;
- exceeding a task's budget or the training cutoff;
- adding channel runs or changing which families are held out;
- shutting down or modifying the AWS instance.