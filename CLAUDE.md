# CLAUDE.md — Underwater Speech Enhancement (CS230 project)

## Project in one paragraph

We study deep-learning reception of underwater voice. Clean speech (LibriSpeech) is
single-sideband (SSB) shifted into the band of a measured at-sea acoustic channel, replayed
through that channel with the `uwa-channels` library (time-varying multipath + Doppler, M
hydrophones), corrupted with the channel's own noise model, shifted back down, and aligned
with the clean speech. A neural enhancer (Demucs, later a WaveNet-style CNN) maps the distorted
audio back to clean speech, and a **frozen** Whisper model transcribes it; the headline metric is
word error rate (WER). Dataset generation and all experiments are complete; see `README.md` for how to reproduce them
and `docs/dev_notes.md` for the development history (task plans, machine roles).

## Environment

- Python 3.10, exact package versions in `requirements.txt` (setup in `README.md`).
- Blackwell GPUs need a PyTorch build for CUDA ≥ 12.8.
- Hardware used for the reported runs and machine-specific notes: `docs/dev_notes.md`.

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
scripts/runs/                   # one-off drivers used for the reported runs (see its README)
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

## Training notes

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

