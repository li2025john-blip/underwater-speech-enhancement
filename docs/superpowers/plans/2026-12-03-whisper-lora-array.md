# whisper_lora_array_2k Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train Whisper small.en with encoder-only LoRA plus a per-frame Transformer front end across 4 hydrophones (residual on hydrophone 0's log-mel), run val-only checks/controls, hand off to AWS.

**Architecture:** `src/array_frontend.py` holds the front end module, the 4-channel log-mel, and a context manager that swaps `log_mel_spectrogram` inside `whisper.transcribe` so `model.transcribe` (the evaluator's call) runs through the front end. `scripts/train_whisper_lora.py` gains an opt-in `array_frontend` config key (off by default → existing runs unchanged) plus `--controls` mode.

**Tech Stack:** PyTorch, openai-whisper, existing `src/lora.py`, pytest.

**Spec:** `docs/superpowers/specs/2026-12-03-whisper-lora-array-design.md`

## Global Constraints
- Config section `whisper_lora_array_2k` merged over `whisper_lora` with all `whisper_lora_enc_2k` keys (data_root data/processed, expected_excluded 1, eval_every 124, parts [encoder]) + `hydrophones: [0,1,2,3]`, `array_frontend: {d: 64, layers: 2, heads: 2, ff: 256, dropout: 0.1, lr: 1.0e-4}`, checkpoints `checkpoints/whisper_lora_array_2k`.
- Front end at init must leave the mel bit-identical (zero weight AND zero bias in the out projection).
- Fairness: front end at init + adapter disabled → val WER exactly 35.986%, hypotheses identical to the plain model.
- Test sets never read. Training cutoff 2026-12-04 07:45 PT (`training_cutoff` already enforced).
- Each hydrophone's log-mel is computed separately with Whisper's own `log_mel_spectrogram`.

## Review Focus
- Utterance longer than one 30 s window / transcribe's padded mel length (N+3000 frames): front end must work on any frame count → test with 3500 frames.
- Mono input passed to the patched transcribe (e.g. AWS evaluator mistake): must raise a clear error, not silently run hydrophone 0 only.
- Resume from latest.pt must restore front-end weights and both optimizer groups → covered by checkpoint round-trip test.
- Context manager must restore the original `log_mel_spectrogram` even on exception → test.
- Default config (no `array_frontend`) must behave exactly as before → existing tests/test_lora.py must still pass.

---

### Task 1: Front end module + 4-channel mel + transcribe patch

**Files:**
- Create: `src/array_frontend.py`
- Test: `tests/test_array_frontend.py`

**Interfaces:**
- Produces: `class ArrayFrontEnd(nn.Module)(n_mels=80, n_ch=4, d=64, layers=2, heads=2, ff=256, dropout=0.1)`; `forward(mels: Tensor[B, M, 80, F], record=False) -> Tensor[B, 80, F]` = `mels[:,0] + residual`; when `record`, sets `self.last_attn = [Tensor[B*F, heads, M, M] per layer]`.
- `multichannel_log_mel(audio: Tensor|ndarray [M, T] float, padding=0) -> Tensor[M, 80, F]` (Whisper's function per channel).
- `array_transcribe_mel(frontend)` context manager: replaces `sys.modules["whisper.transcribe"].log_mel_spectrogram` with `f(audio, n_mels, padding, device=None)` that requires audio of shape (M, T) with M == frontend.n_ch (else `ValueError`), returns `frontend(multichannel_log_mel(audio, padding).to(dev)[None])[0]` in float32 under no_grad; restores the original on exit.
- `save_state(fe) -> dict` (`{"config": ..., "state": ...}`), `load_frontend(d: dict, device) -> ArrayFrontEnd`.

- [ ] **Step 1: Write failing tests**: `test_init_is_exact_identity` (random mels (2,4,80,50) → `torch.equal(fe(m), m[:,0])`); `test_param_count_about_110k` (90k < n < 130k, print it); `test_attention_only_across_hydrophones` (changing frame 7 of hydrophone 2 after perturbing out-proj changes only output frame 7); `test_record_attention_shape_and_rows_sum_to_1`; `test_any_frame_count` (F=3500); `test_multichannel_mel_channel0_equals_whisper` (`torch.equal` with `whisper.log_mel_spectrogram(x[0], padding=480000)`); `test_patch_restores_on_exception`; `test_patched_mel_rejects_mono`; `test_gradients_reach_all_params` (after one backward with nonzero loss, every front-end param has grad; out-proj grad nonzero).
- [ ] **Step 2: Run** `pytest tests/test_array_frontend.py -q` → FAIL (module missing).
- [ ] **Step 3: Implement** `src/array_frontend.py`: pre-LN layer = `x + MHA(LN(x))`, `x + MLP(LN(x))` with GELU; hand-written MHA (qkv Linear, softmax over the M keys, dropout on attention); tokens = `in_proj(mels.permute(0,3,1,2)) + ch_emb` → (B·F, M, d); mean over M; final LN then `out_proj` zero-init.
- [ ] **Step 4: Run** tests → PASS.
- [ ] **Step 5: Commit** `git add src/array_frontend.py tests/test_array_frontend.py && git commit`.

### Task 2: Training integration (opt-in), fairness, checkpoints

**Files:**
- Modify: `scripts/train_whisper_lora.py` (read_split, batch_tensors, loss_fn, fairness, train, state/resume, main), `configs/data.yaml` (new sections `whisper_lora_array_2k`, `whisper_lora_array_2k_pilot` with `eval_wer_n: 50`, `eval_every: 31`)
- Test: `tests/test_lora_array.py`

**Interfaces:**
- Consumes: Task 1.
- `read_split(lc, split, exclude_flagged)` returns rx of shape (T, M) int16 when `lc.get("hydrophones")`, else (T,) as now.
- `batch_tensors(...)` returns mels (B, M, 80, 3000) for multichannel rx, (B, 80, 3000) otherwise.
- `loss_fn(model, mel, inp, tgt, amp, frontend=None)`: applies `frontend(mel.float())` outside autocast when given.
- `transcribe_all(model, items, cfg, frontend=None)`: when given, passes `rx.T / 32768` inside `array_transcribe_mel(frontend)`.
- Optimizer: two param groups `[{"params": lora, "lr_scale": 1}, {"params": fe, "lr_scale": fe_lr/lora_lr}]`, `g["lr"] = lr_at(step) * g["lr_scale"]`; clip over both.
- Checkpoints (`best_wer.pt`, `latest.pt`) add `"frontend": save_state(fe)`; resume loads it.
- Val WER subset: `lc.get("eval_wer_n")` first-k by fixed seed (pilot only); full run uses all 200.

- [ ] **Step 1: Failing tests**: `test_read_split_multichannel` (tiny split, shape (T,4)); `test_batch_tensors_multichannel_shape`; `test_loss_with_init_frontend_equals_mono_loss` (tiny stand-in? use real small.en on CPU is too slow → monkeypatch model with a stub taking mel and returning logits from mel mean; assert equal losses); `test_transcribe_all_with_frontend_passes_4ch_mel` (stub `model.transcribe` capturing patched `log_mel_spectrogram` call result equals h0 mel at init); `test_checkpoint_roundtrip_restores_frontend_and_groups`; `test_default_config_unchanged` (no `hydrophones` → (T,) and 3-D mels).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** the interfaces above; fairness with `array_frontend` set also runs the 4-ch path (fresh front end, adapter disabled) and records `frontend_init_wer`, `frontend_init_hyps_identical_to_plain`, `mel_max_abs_diff`; `pass` requires identical hyps and diff == 0. Print front-end parameter count at startup.
- [ ] **Step 4: Run** `pytest tests/test_array_frontend.py tests/test_lora_array.py tests/test_lora.py -q` → PASS.
- [ ] **Step 5: GPU checks**: `--section whisper_lora_array_2k --fairness` → 35.986%, identical; `--probe 16` → peak < 7 GiB (else batch 8 × accumulation 2).
- [ ] **Step 6: Commit.**

### Task 3: Val controls and attention statistics

**Files:**
- Modify: `scripts/train_whisper_lora.py` (`--controls` mode)
- Test: `tests/test_lora_array.py`

**Interfaces:**
- `control_inputs(rx: ndarray[T,4], mode: str) -> ndarray[T,4]`; modes `normal`, `copy_h0_all`, `copy_h0_to_1`, `copy_h0_to_2`, `copy_h0_to_3`.
- `--controls` loads `best_wer.pt` (adapter + front end), scores val WER (all 200) for each mode plus `frontend_off` (residual zeroed: plain mono h0 with adapter), writes `controls.json`; computes attention mean per layer/head over speech frames only (`len(rx)//160` frames per utterance) as 4×4 query×key matrices plus key marginals → `attention.json`.

- [ ] **Step 1: Failing tests**: `test_control_inputs` (each mode copies exactly the right channels, never modifies the input array); `test_attention_stats_speech_frames_only` (stub front end with known attention; padded frames excluded).
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS. **Step 5: Commit.**

### Task 4: Pilot, full run, controls, handoff

- [ ] Pilot: `--section whisper_lora_array_2k_pilot --train-limit 500 --max-steps 93 --tag pilot` (~10 min); check loss falls, memory, val WER (n=50) moves.
- [ ] Full: `tmux new -d -s whisper_lora_array_2k` → `logs/whisper_lora_array_2k.log`.
- [ ] `--controls`; reload best_wer.pt reproduces logged WER.
- [ ] README (loading, evaluator snippet with `array_transcribe_mel`, per-hydrophone normalization, polarity note, requested scoring/comparisons, copied-h0 control on test sets, attention caveat, best + mean-of-3 val WER), config.yaml; rsync best_wer.pt, config.yaml, README.md, train_log.csv, train_curves.png, fairness.json, controls.json, attention.json; SHA-256 match. Commit code/config; update memory.
