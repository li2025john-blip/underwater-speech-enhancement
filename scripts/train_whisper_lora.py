"""P2a: LoRA-adapt Whisper small.en on raw received audio (hydrophone 0). No enhancer.

  python scripts/train_whisper_lora.py --fairness            # adapter off must reproduce raw val WER
  python scripts/train_whisper_lora.py --probe 4,8,12,16     # GPU memory / speed per batch size
  python scripts/train_whisper_lora.py --max-steps 300 --tag pilot   # pilot
  python scripts/train_whisper_lora.py --stop-at "2026-12-03 08:30"  # full run (resumes latest.pt)
  python scripts/train_whisper_lora.py --section whisper_lora_2k [--fairness]   # control on the original 2000

Data: whisper_lora.data_root (processed_v2) train, hydrophone 0 of {id}_rx.flac, examples with
align_fail excluded; target = LibriSpeech transcript. Val = the whole val split (200), as in
results/val_reference.csv. Test sets are never read.

Input/target format matches what the evaluator decodes (src/asr.py: model.transcribe defaults,
i.e. timestamp mode, 30 s window): log-mel of the utterance zero-padded to 30 s; tokens
[sot, <|0.00|>, text, <|end|>, eot] with <|end|> = utterance duration on the 20 ms grid
(whisper_lora.p_timestamps of examples; the rest [sot, <|notimestamps|>, text, eot]). Text =
transcript lower-cased (EnglishTextNormalizer removes case and punctuation for scoring anyway).

Selection: best_wer.pt = lowest val WER (all 200, Whisper settings of CLAUDE.md, corpus WER after
EnglishTextNormalizer), every eval_every steps. latest.pt = resume state. Log CSV + curves in the
checkpoint directory (results/ belongs to the AWS session).
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.array_frontend import (ArrayFrontEnd, ArrayFrontEndV2, array_transcribe_mel, load_frontend,  # noqa: E402
                                multichannel_log_mel, save_state)
from src.lora import adapter_state, apply_lora, set_lora_enabled  # noqa: E402
from src.metrics import corpus_wer  # noqa: E402

LOG_FIELDS = ["step", "epoch", "train_loss", "val_loss", "val_wer", "val_wer_n", "lr", "batch_size",
              "n_train", "seconds", "gpu_max_gib"]


# --- data ------------------------------------------------------------------------------------

def read_split(lc, split, exclude_flagged):
    """[(id, transcript, rx int16)] in metadata order; (items, excluded ids). rx is (T,) for
    lc["hydrophone"], or (T, M) when lc["hydrophones"] lists several (whisper_lora_array_2k)."""
    d = ROOT / lc["data_root"] / split
    with open(d / "metadata.csv", newline="") as f:
        meta = list(csv.DictReader(f))
    excluded = [m["id"] for m in meta if exclude_flagged and m["align_fail"] == "True"]
    keep = [m for m in meta if m["id"] not in set(excluded)]
    h = list(lc["hydrophones"]) if lc.get("hydrophones") else lc["hydrophone"]
    from concurrent.futures import ThreadPoolExecutor

    if lc.get("rx_root"):          # whisper_lora_cbf_2k: aligned multichannel rx {rx_root}/{split}/{id}.flac (align_rx.py)
        rsrc = ROOT / lc["rx_root"] / split

        def load(m):
            p = rsrc / f"{m['id']}.flac"
            if not p.exists():
                raise FileNotFoundError(f"rx_root has no {p}")
            return (m["id"], m["transcript"], sf.read(p, dtype="int16")[0][:, h].copy())
    elif lc.get("input_root"):       # whisper_lora_enc_das_2k: one-channel inputs {input_root}/{split}/{id}.flac
        src = ROOT / lc["input_root"] / split  # (e.g. baselines.py delay_and_sum outputs); metadata from data_root

        def load(m):
            p = src / f"{m['id']}.flac"
            if not p.exists():
                raise FileNotFoundError(f"input_root has no {p}")
            return (m["id"], m["transcript"], sf.read(p, dtype="int16")[0].copy())
    elif lc.get("append_input_root"):   # whisper_lora_array_das_2k: hydrophones + {append_input_root}/{split}/{id}.flac
        roots = lc["append_input_root"]                      # as the last channel(s) -> (T, M + n_roots); a list of
        extras = [ROOT / r / split for r in ([roots] if isinstance(roots, str) else roots)]   # roots in order (fusion)

        def load(m):
            rx = sf.read(d / m["rx_path"], dtype="int16")[0][:, h]
            cols = [rx]
            for extra in extras:
                p = extra / f"{m['id']}.flac"
                if not p.exists():
                    raise FileNotFoundError(f"append_input_root has no {p}")
                y = sf.read(p, dtype="int16")[0]
                if len(y) != len(rx):
                    raise ValueError(f"{p}: length {len(y)} != rx length {len(rx)}")
                cols.append(y)
            return (m["id"], m["transcript"], np.column_stack(cols))
    else:
        def load(m):
            return (m["id"], m["transcript"], sf.read(d / m["rx_path"], dtype="int16")[0][:, h].copy())
    with ThreadPoolExecutor(8) as ex:
        items = list(ex.map(load, keep))
    return items, excluded


def target_tokens(tok, text, n_samples, fs, timestamps):
    body = tok.encode(" " + text.strip().lower())
    if timestamps:
        end = min(n_samples / fs, 30.0)
        t_end = tok.timestamp_begin + int(round(end / 0.02))
        return [tok.sot, tok.timestamp_begin] + body + [t_end, tok.eot]
    return [tok.sot, tok.no_timestamps] + body + [tok.eot]


def frontend_kind(lc):
    return (lc.get("array_frontend") or {}).get("kind")


def shared_anchor(lc):
    """whisper_lora_array_v2_2k: the source whose normalization all log-mels share, else None (separate)."""
    fc = lc.get("array_frontend") or {}
    return fc.get("anchor", 0) if fc.get("shared_norm") else None


def batch_tensors(batch, tok, fs, rng, p_ts, device, with_frames=False, shared_anchor=None, spec=False):
    """Log-mels (B, 80, 3000) [or (B, M, 80, 3000) for multichannel rx] per example (Whisper's own per-utterance clamp) and padded tokens."""
    import whisper

    mels, seqs = [], []
    for _, text, rx in batch:
        a = torch.from_numpy(rx.astype(np.float32) / 32768.0).to(device)
        if spec:                    # whisper_lora_cbf_2k: complex STFT per hydrophone -> (M, 201, 3000)
            from src.cbf_frontend import whisper_stft
            mels.append(whisper_stft(whisper.pad_or_trim(a.T.contiguous())))
        elif rx.ndim == 2:          # (T, M): each hydrophone's log-mel separately -> (M, 80, 3000)
            mels.append(multichannel_log_mel(whisper.pad_or_trim(a.T.contiguous()), shared_anchor=shared_anchor))
        else:
            mels.append(whisper.log_mel_spectrogram(whisper.pad_or_trim(a)))
        seqs.append(target_tokens(tok, text, len(rx), fs, rng.random() < p_ts))
    L = max(len(s) for s in seqs)
    inp = torch.full((len(seqs), L - 1), tok.eot, dtype=torch.long)
    tgt = torch.full((len(seqs), L - 1), -100, dtype=torch.long)
    for i, s in enumerate(seqs):
        inp[i, : len(s) - 1] = torch.tensor(s[:-1])
        tgt[i, : len(s) - 1] = torch.tensor(s[1:])
    if with_frames:                 # content frames per example (hop 160), for the front end's padding mask
        frames = torch.tensor([min(len(rx) // 160, 3000) for _, _, rx in batch], device=device)
        return torch.stack(mels), inp.to(device), tgt.to(device), frames
    return torch.stack(mels), inp.to(device), tgt.to(device)


# --- model -----------------------------------------------------------------------------------

def load_base(cfg, device):
    import whisper
    return whisper.load_model(cfg["whisper"]["model"], device=device)


def enable_grad_checkpointing(model):
    """Recompute encoder blocks in backward (activations of 1500 frames dominate memory)."""
    from torch.utils.checkpoint import checkpoint

    for blk in model.encoder.blocks:
        f = blk.forward
        blk.forward = (lambda f: lambda x, *a, **k: checkpoint(f, x, *a, use_reentrant=False, **k))(f)


def loss_fn(model, mel, inp, tgt, amp, frontend=None, n_frames=None):
    if frontend is not None:        # float32, outside autocast (as at inference): (B, M, 80, F) -> (B, 80, F)
        mel = frontend(mel if mel.is_complex() else mel.float(), n_frames=n_frames)
    with torch.autocast("cuda", dtype=amp, enabled=mel.is_cuda):
        logits = model(mel, inp)
    return torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), tgt, ignore_index=-100)


def transcribe_all(model, items, cfg, frontend=None):
    """Exactly src/asr.py's call (fixed CLAUDE.md settings), on this model instance. With a front end,
    rx is (T, M) and transcribe gets (M, T) audio through array_transcribe_mel (same decoding call)."""
    import contextlib
    wc = cfg["whisper"]
    model.eval()
    if frontend is not None:
        frontend.eval()
    out = []
    with array_transcribe_mel(frontend) if frontend is not None else contextlib.nullcontext():
        for _, _, rx in items:
            a = rx.astype(np.float32) / 32768.0
            r = model.transcribe(a.T if frontend is not None else a, temperature=wc["temperature"],
                                 language=wc["language"], condition_on_previous_text=wc["condition_on_previous_text"],
                                 fp16=next(model.parameters()).is_cuda)
            out.append(r["text"])
    return out


def build_optimizer(lora_params, frontend, lc):
    """AdamW; with a front end, a second group whose lr is array_frontend.lr (same schedule shape)."""
    groups = [{"params": list(lora_params), "lr_scale": 1.0}]
    if frontend is not None:
        gate = [frontend.gate] if lc["array_frontend"].get("gate_lr") else []   # array v2: a scalar gate, own lr
        groups.append({"params": [p for p in frontend.parameters() if not any(p is g for g in gate)],
                       "lr_scale": lc["array_frontend"]["lr"] / lc["lr"]})
        if gate:                                       # (Adam moves a scalar ~lr per step: 1e-4 x 372 steps < 0.04)
            groups.append({"params": gate, "lr_scale": lc["array_frontend"]["gate_lr"] / lc["lr"], "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=lc["lr"], weight_decay=lc["weight_decay"])


def set_lrs(opt, lr):
    for g in opt.param_groups:
        g["lr"] = lr * g.get("lr_scale", 1.0)      # checkpoints from before the groups have no scale


def make_frontend(lc, device):
    fc = {k: v for k, v in lc["array_frontend"].items() if k not in ("lr", "gate_lr")}   # optimizer settings
    cls = ArrayFrontEndV2 if fc.get("kind") == "v2" else ArrayFrontEnd
    if fc.get("kind") == "cbf":
        from src.cbf_frontend import CBFFrontEnd
        cls = CBFFrontEnd
    roots = lc.get("append_input_root")
    n_ch = len(lc["hydrophones"]) + (0 if not roots else 1 if isinstance(roots, str) else len(roots))  # + appended
    return cls(n_ch=n_ch, **fc).to(device)


def restore_frontend(ck, frontend, opt=None):
    frontend.load_state_dict(ck["frontend"]["state"])
    if opt is not None and "optimizer" in ck:
        opt.load_state_dict(ck["optimizer"])


@torch.no_grad()
def val_loss(model, items, tok, cfg, lc, device, amp, frontend=None):
    model.eval()
    if frontend is not None:
        frontend.eval()
    rng = np.random.default_rng(lc["seed"])       # fixed token formats, comparable across evals
    tot, n = 0.0, 0
    for i in range(0, len(items), lc["batch_size"]):
        mel, inp, tgt, nf = batch_tensors(items[i:i + lc["batch_size"]], tok, cfg["audio"]["fs"], rng,
                                          lc["p_timestamps"], device, with_frames=True,
                                                shared_anchor=shared_anchor(lc), spec=frontend_kind(lc) == "cbf")
        k = int((tgt != -100).sum())
        tot += float(loss_fn(model, mel, inp, tgt, amp, frontend, nf)) * k
        n += k
    return tot / n


def _save(obj, path):
    tmp = path.with_name(path.name + ".partial")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# --- modes -----------------------------------------------------------------------------------

def fairness_cbf(cfg, lc, device):
    """whisper_lora_cbf_2k. Exact: the init front end's log-mel = Whisper's log-mel of the mean of the aligned
    channels (within 1e-3), and the disabled / fresh adapter reproduce the plain model's hypotheses on that mean.
    Reported, not required: the init model's val WER vs delay_and_sum -> plain Whisper (25.357%)."""
    import whisper
    items4, _ = read_split(lc, "val", exclude_flagged=False)
    mono = [(i, t, rx.astype(np.float32).mean(axis=1)) for i, t, rx in items4]
    refs = [t for _, t, _ in items4]
    model = load_base(cfg, device)
    t0 = time.time()
    plain = transcribe_all(model, mono, cfg)
    apply_lora(model, lc)
    set_lora_enabled(model, False)
    off = transcribe_all(model, mono, cfg)
    set_lora_enabled(model, True)
    fresh = transcribe_all(model, mono, cfg)
    set_lora_enabled(model, False)
    torch.manual_seed(lc["seed"])
    fe = make_frontend(lc, device).eval()
    diff = 0.0
    for _, _, rx in items4:
        a = rx.astype(np.float32) / 32768.0
        y = fe.log_mel_from_audio(a.T, padding=480000).cpu()
        diff = max(diff, float((y - whisper.log_mel_spectrogram(torch.from_numpy(a.mean(axis=1)), padding=480000)).abs().max()))
    arr = transcribe_all(model, items4, cfg, fe)
    set_lora_enabled(model, True)
    das = lc.get("fairness_reference_wer")
    res = {"n_utts": len(items4), "das_plain_reference_wer": das,
           "plain_mean_of_aligned_wer": corpus_wer(refs, plain), "adapter_disabled_wer": corpus_wer(refs, off),
           "fresh_adapter_enabled_wer": corpus_wer(refs, fresh),
           "disabled_hyps_identical_to_plain": off == plain, "fresh_hyps_identical_to_plain": fresh == plain,
           "frontend_init_wer": corpus_wer(refs, arr), "frontend_init_hyps_equal_to_plain_mean": int(sum(a == b for a, b in zip(arr, plain))),
           "mel_max_abs_diff": diff, "frontend_params": sum(p.numel() for p in fe.parameters()),
           "seconds": round(time.time() - t0, 1)}
    res["frontend_init_vs_das_points"] = None if das is None else round(100 * (res["frontend_init_wer"] - das), 3)
    res["pass"] = bool(res["disabled_hyps_identical_to_plain"] and res["fresh_hyps_identical_to_plain"] and diff < 1e-3)
    out = ROOT / lc["checkpoints"]
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "fairness.json", "w"), indent=2)
    print(json.dumps(res, indent=2))
    return res


def controls_cbf(cfg, lc, device):
    """whisper_lora_cbf_2k val controls with best_wer.pt: normal, h0 copied into all 4 inputs, weights frozen at
    initialization (1/4, same trained adapter); weight statistics over speech frames."""
    from src.lora import load_adapter
    out = ROOT / lc["checkpoints"]
    model = load_base(cfg, device)
    ck = load_adapter(model, out / "best_wer.pt", device, allow_frontend=True)
    fe = load_frontend(ck["frontend"], device)
    val, _ = read_split(lc, "val", exclude_flagged=False)
    refs = [t for _, t, _ in val]
    res = {"checkpoint_step": ck["step"], "logged_val_wer": ck.get("val_wer"), "n_utts": len(val)}
    from src.cbf_frontend import whisper_stft
    mag, re, dev_, n = np.zeros(fe.n_ch), np.zeros(fe.n_ch), np.zeros(fe.n_ch), 0
    with torch.no_grad():
        for _, _, rx in val:
            spec = whisper_stft(torch.from_numpy((rx.astype(np.float32) / 32768.0).T.copy())).to(device)
            k = len(rx) // 160
            fe(spec[None], record=True)
            w = fe.last_weights[0][..., :k]                                   # (C, 201, k)
            mag += w.abs().sum((1, 2)).double().cpu().numpy()
            re += w.real.sum((1, 2)).double().cpu().numpy()
            dev_ += (w - 1.0 / fe.n_ch).abs().sum((1, 2)).double().cpu().numpy()
            n += w.shape[1] * w.shape[2]
    res["weight_stats"] = {"mean_abs_w": (mag / n).tolist(), "mean_real_w": (re / n).tolist(),
                           "mean_abs_w_minus_init": (dev_ / n).tolist(), "init": 1.0 / fe.n_ch, "bins_x_frames": n}
    for mode in control_modes_cbf():
        t0 = time.time()
        if mode == "weights_init":
            fe0 = load_frontend(ck["frontend"], device)
            fe0.reset_weights()
            hyps = transcribe_all(model, val, cfg, fe0)
        else:
            hyps = transcribe_all(model, [(i, t, control_inputs(rx, mode)) for i, t, rx in val], cfg, fe)
        res[mode] = corpus_wer(refs, hyps)
        print(f"{mode:14s} val WER {100 * res[mode]:.2f}%  ({time.time() - t0:.0f}s)", flush=True)
    res["reload_reproduces_logged"] = res["logged_val_wer"] is not None and abs(res["normal"] - res["logged_val_wer"]) < 1e-6
    json.dump(res, open(out / "controls.json", "w"), indent=2)
    print(json.dumps(res), flush=True)
    return res


def fairness(cfg, lc, device):
    """Adapter disabled (and a fresh, zero-B adapter enabled) vs the raw val reference."""
    if frontend_kind(lc) == "cbf":
        return fairness_cbf(cfg, lc, device)
    items4, _ = read_split(lc, "val", exclude_flagged=False)
    anchor = (lc.get("array_frontend") or {}).get("anchor", 0)     # the input the untrained model equals
    items = [(i, t, rx[:, anchor].copy()) if rx.ndim == 2 else (i, t, rx) for i, t, rx in items4]  # mono
    if anchor:                 # whisper_lora_array_dasanchor_2k: reference = evaluator's transcribe on the anchor
        from src.asr import transcribe
        raw_ref = corpus_wer([t for _, t, _ in items], transcribe([rx.astype(np.float32) / 32768.0
                                                                  for _, _, rx in items], cfg))
        reference = f"src.asr.transcribe on input anchor {anchor} ({lc.get('append_input_root')}/val)"
    elif lc.get("input_root"):   # e.g. delay_and_sum val: reference = the evaluator's own transcribe on it
        from src.asr import transcribe
        raw_ref = corpus_wer([t for _, t, _ in items], transcribe([rx.astype(np.float32) / 32768.0
                                                                  for _, _, rx in items], cfg))
        reference = f"src.asr.transcribe on {lc['input_root']}/val"
    else:
        ref = {r["condition"]: r for r in csv.DictReader(open(ROOT / "results" / "val_reference.csv"))}
        raw_ref = float(next(v for k, v in ref.items() if k.startswith("raw"))["wer"])
        reference = "results/val_reference.csv raw (hydrophone 0)"
    model = load_base(cfg, device)
    t0 = time.time()
    plain = transcribe_all(model, items, cfg)
    apply_lora(model, lc)
    set_lora_enabled(model, False)
    off = transcribe_all(model, items, cfg)
    set_lora_enabled(model, True)
    fresh = transcribe_all(model, items, cfg)
    refs = [t for _, t, _ in items]
    array = {}
    if lc.get("array_frontend"):
        # front end at initialization + adapter disabled, through the 4-channel transcribe path
        from src.array_frontend import multichannel_log_mel
        import whisper
        set_lora_enabled(model, False)
        torch.manual_seed(lc["seed"])
        fe = make_frontend(lc, device).eval()
        arr = transcribe_all(model, items4, cfg, fe)
        set_lora_enabled(model, True)
        diff = 0.0
        with array_transcribe_mel(fe):
            patched = sys.modules["whisper.transcribe"].log_mel_spectrogram
            for _, _, rx in items4:
                a = rx.astype(np.float32) / 32768.0
                ref_mel = whisper.log_mel_spectrogram(a[:, anchor].copy(), 80, padding=480000)
                diff = max(diff, float((patched(a.T, 80, padding=480000).cpu() - ref_mel).abs().max()))
        array = {"frontend_init_adapter_disabled_wer": corpus_wer(refs, arr),
                 "frontend_init_hyps_identical_to_plain": arr == plain, "mel_max_abs_diff": diff,
                 "frontend_params": sum(p.numel() for p in fe.parameters())}
    res = {"n_utts": len(items), "reference": reference, "raw_reference_wer": raw_ref,
           "plain_model_wer": corpus_wer(refs, plain), "adapter_disabled_wer": corpus_wer(refs, off),
           "fresh_adapter_enabled_wer": corpus_wer(refs, fresh),
           "disabled_hyps_identical_to_plain": off == plain, "fresh_hyps_identical_to_plain": fresh == plain,
           "seconds": round(time.time() - t0, 1)}
    res["abs_diff_points"] = round(100 * abs(res["adapter_disabled_wer"] - raw_ref), 3)
    res["pass"] = res["abs_diff_points"] <= lc["fairness_tolerance_points"]
    if array:
        res.update(array)
        res["pass"] = bool(res["pass"] and array["frontend_init_hyps_identical_to_plain"]
                           and array["mel_max_abs_diff"] == 0.0
                           and round(array["frontend_init_adapter_disabled_wer"], 5) == round(raw_ref, 5))  # csv has 5 dp
    out = ROOT / lc["checkpoints"]
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "fairness.json", "w"), indent=2)
    print(json.dumps(res, indent=2))
    return res


def probe(cfg, lc, device, sizes):
    import whisper
    tok = whisper.tokenizer.get_tokenizer(False)
    items, _ = read_split(lc, "val", exclude_flagged=False)
    items = sorted(items, key=lambda x: -len(x[2]))      # longest utterances: worst-case tokens
    model = load_base(cfg, device)
    params = apply_lora(model, lc)
    fe = make_frontend(lc, device) if lc.get("array_frontend") else None
    if lc["grad_checkpointing"]:
        enable_grad_checkpointing(model)
    model.train()
    opt = build_optimizer(params, fe, {**lc, "weight_decay": 0.0})
    amp = getattr(torch, lc["amp_dtype"])
    rng = np.random.default_rng(0)
    for bs in sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            t0 = None
            for it in range(6):
                if it == 2:
                    torch.cuda.synchronize()
                    t0 = time.time()
                mel, inp, tgt, nf = batch_tensors(items[:bs], tok, cfg["audio"]["fs"], rng, 1.0, device, with_frames=True,
                                                shared_anchor=shared_anchor(lc), spec=frontend_kind(lc) == "cbf")
                loss = loss_fn(model, mel, inp, tgt, amp, fe, nf)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            torch.cuda.synchronize()
            dt = (time.time() - t0) / 4
            print(f"batch {bs:3d}: peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB allocated, "
                  f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GiB reserved, {bs / dt:.1f} utt/s", flush=True)
        except torch.OutOfMemoryError:
            print(f"batch {bs:3d}: OOM", flush=True)
            opt.zero_grad(set_to_none=True)
            break


def train(cfg, lc, device, stop_at=None, max_steps=None, tag="", train_limit=None):
    import whisper
    tok = whisper.tokenizer.get_tokenizer(False)
    fs = cfg["audio"]["fs"]
    out = ROOT / lc["checkpoints"] / tag if tag else ROOT / lc["checkpoints"]
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train_log.csv"

    items, excluded = read_split(lc, "train", exclude_flagged=True)
    if lc.get("expected_excluded") is not None and len(excluded) != lc["expected_excluded"]:
        raise ValueError(f"{len(excluded)} flagged train examples, expected {lc['expected_excluded']}: {excluded}")
    if train_limit:
        items = items[:train_limit]
    val, _ = read_split(lc, "val", exclude_flagged=False)
    val_wer_items = val
    if lc.get("eval_wer_n"):           # pilot: fixed subset (seeded), val loss still on all of val
        pick = np.random.default_rng(lc["seed"]).choice(len(val), size=lc["eval_wer_n"], replace=False)
        val_wer_items = [val[i] for i in sorted(pick)]
    val_refs = [t for _, t, _ in val_wer_items]
    print(f"train {len(items)} (excluded {len(excluded)} flagged: {excluded}), val {len(val)}", flush=True)

    torch.manual_seed(lc["seed"])
    model = load_base(cfg, device)
    params = apply_lora(model, lc)
    n_lora = sum(p.numel() for p in params)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"LoRA trainable parameters: {n_lora:,} of {n_all:,} ({100 * n_lora / n_all:.2f}%)", flush=True)
    fe = make_frontend(lc, device) if lc.get("array_frontend") else None
    if fe is not None:
        print(f"array front end: {sum(p.numel() for p in fe.parameters()):,} parameters "
              f"({fe.config}), lr {lc['array_frontend']['lr']}, hydrophones {lc['hydrophones']}", flush=True)
    trainable = params + (list(fe.parameters()) if fe is not None else [])
    if lc["grad_checkpointing"]:
        enable_grad_checkpointing(model)
    amp = getattr(torch, lc["amp_dtype"])
    opt = build_optimizer(params, fe, lc)
    bs = lc["batch_size"]
    steps_per_epoch = len(items) // bs
    total = max_steps or lc["max_epochs"] * steps_per_epoch

    def lr_at(step):                   # linear warmup, then cosine to lr_min_fraction * lr
        if step < lc["warmup_steps"]:
            return lc["lr"] * (step + 1) / lc["warmup_steps"]
        p = min(1.0, (step - lc["warmup_steps"]) / max(1, total - lc["warmup_steps"]))
        return lc["lr"] * (lc["lr_min_fraction"] + (1 - lc["lr_min_fraction"]) * 0.5 * (1 + math.cos(math.pi * p)))

    step, best_wer, t_used = 0, float("inf"), 0.0
    latest = out / "latest.pt"
    if latest.exists():
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["adapter"], strict=False)
        if fe is not None:
            restore_frontend(ck, fe)
        opt.load_state_dict(ck["optimizer"])
        step, best_wer, t_used = ck["step"], ck["best_wer"], ck["seconds"]
        print(f"resumed from {latest}: step {step}, best val WER {best_wer:.4f}", flush=True)

    new_log = not log_path.exists()
    flog = open(log_path, "a", newline="")
    w = csv.DictWriter(flog, fieldnames=LOG_FIELDS)
    if new_log:
        w.writeheader()

    def evaluate(step, epoch, train_loss, t0):
        vl = val_loss(model, val, tok, cfg, lc, device, amp, fe)
        hyps = transcribe_all(model, val_wer_items, cfg, fe)
        wer = corpus_wer(val_refs, hyps)
        row = {"step": step, "epoch": round(epoch, 3), "train_loss": train_loss, "val_loss": round(vl, 5),
               "val_wer": round(wer, 6), "val_wer_n": len(val_wer_items), "lr": lr_at(step), "batch_size": bs,
               "n_train": len(items), "seconds": round(t_used + time.time() - t0, 1),
               "gpu_max_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else ""}
        w.writerow(row)
        flog.flush()
        model.train()
        if fe is not None:
            fe.train()
        return wer, vl

    def state(step):
        return {"adapter": adapter_state(model), "lora_config": {k: lc[k] for k in
                ("r", "alpha", "dropout", "parts", "attn_targets", "mlp")},
                "whisper_model": cfg["whisper"]["model"], "step": step,
                **({"frontend": save_state(fe), "hydrophones": list(lc["hydrophones"])} if fe is not None else {})}

    t0 = time.time()
    if step == 0:
        wer, vl = evaluate(0, 0.0, "", t0)          # step 0 = base model (adapter B = 0)
        print(f"step 0: val loss {vl:.4f}, val WER {100 * wer:.2f}%", flush=True)
    model.train()
    if fe is not None:
        fe.train()
    losses = []
    while step < total:
        epoch, k = divmod(step, steps_per_epoch)
        order = np.random.default_rng([lc["seed"], epoch]).permutation(len(items))
        rng = np.random.default_rng([lc["seed"], epoch, k])
        batch = [items[i] for i in order[k * bs:(k + 1) * bs]]
        mel, inp, tgt, nf = batch_tensors(batch, tok, fs, rng, lc["p_timestamps"], device, with_frames=True,
                                                shared_anchor=shared_anchor(lc), spec=frontend_kind(lc) == "cbf")
        set_lrs(opt, lr_at(step))
        loss = loss_fn(model, mel, inp, tgt, amp, fe, nf)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, lc["grad_clip"])
        opt.step()
        step += 1
        losses.append(float(loss))
        if step % 50 == 0:
            print(f"step {step}/{total} epoch {step / steps_per_epoch:.2f} loss {np.mean(losses[-50:]):.4f} "
                  f"lr {lr_at(step):.2e} {time.time() - t0:.0f}s", flush=True)
        stop = stop_at is not None and datetime.now() >= stop_at
        if step % lc["eval_every"] == 0 or step == total or stop:
            tl = round(float(np.mean(losses)), 5)
            losses = []
            wer, vl = evaluate(step, step / steps_per_epoch, tl, t0)
            msg = f"step {step}: train {tl:.4f} val loss {vl:.4f} val WER {100 * wer:.2f}%"
            if wer < best_wer:
                best_wer = wer
                _save({**state(step), "val_wer": wer, "val_loss": vl}, out / "best_wer.pt")
                msg += "  -> best_wer.pt"
            _save({**state(step), "optimizer": opt.state_dict(), "best_wer": best_wer,
                   "seconds": t_used + time.time() - t0}, latest)
            print(msg, flush=True)
        if stop:
            print(f"stop-at {stop_at} reached at step {step}", flush=True)
            break
    flog.close()
    plot_curves(log_path, out / "train_curves.png")
    return out


SNR_BINS = [(-np.inf, 2.5, "~0 dB (<2.5)"), (2.5, 7.5, "~5 dB (2.5-7.5)"), (7.5, 15, "~10 dB (7.5-15)"),
            (15, np.inf, "~20 dB (>=15)")]           # val SNRs are uniform -5..30; bins around the test grid 0/5/10/20


def frontend_stats(fe, items, snrs, device):
    """whisper_lora_array_v2_2k: gate value and mean per-frame selection weight per source over speech frames,
    overall and per requested-SNR bin. items [(id, text, rx int16 (T, M))], snrs {id: snr_db}."""
    sa = fe.anchor if fe.config.get("shared_norm") else None
    tot, n = np.zeros(fe.n_ch), 0
    by = {lab: [np.zeros(fe.n_ch), 0] for _, _, lab in SNR_BINS}
    fe.eval()
    with torch.no_grad():
        for uid, _, rx in items:
            mels = multichannel_log_mel((rx.astype(np.float32) / 32768.0).T, shared_anchor=sa).to(device)
            fe(mels[None].float(), record=True)
            k = min(len(rx) // 160, fe.last_weights.shape[1])
            w = fe.last_weights[0, :k].double().sum(0).cpu().numpy()
            tot += w
            n += k
            lab = next(lab for lo, hi, lab in SNR_BINS if lo <= snrs[uid] < hi)
            by[lab][0] += w
            by[lab][1] += k
    return {"gate": float(fe.gate), "frames": n, "weights_all": (tot / n).tolist(),
            "weights_by_snr": {lab: (v / k).tolist() for lab, (v, k) in by.items() if k},
            "frames_by_snr": {lab: k for lab, (_, k) in by.items()}}


def val_snrs(lc):
    with open(ROOT / lc["data_root"] / "val" / "metadata.csv", newline="") as f:
        return {m["id"]: float(m["snr_requested_db"]) for m in csv.DictReader(f)}


def frontend_stats_cli(cfg, lc, device):
    """--frontend-stats: gate and selection weights of best_wer.pt in lc['checkpoints'] (no transcription)."""
    out = ROOT / lc["checkpoints"]
    ck = torch.load(out / "best_wer.pt", map_location="cpu", weights_only=False)
    fe = load_frontend(ck["frontend"], device)
    val, _ = read_split(lc, "val", exclude_flagged=False)
    st = {"checkpoint_step": ck["step"], **frontend_stats(fe, val, val_snrs(lc), device)}
    json.dump(st, open(out / "frontend_stats.json", "w"), indent=2)
    print(json.dumps(st), flush=True)
    return st


def reload_check(cfg, lc, device):
    """Adapter-only best_wer.pt: reload into a fresh model, transcribe val (all 200), compare with the logged WER."""
    from src.lora import load_adapter
    out = ROOT / lc["checkpoints"]
    model = load_base(cfg, device)
    ck = load_adapter(model, out / "best_wer.pt", device)          # refuses front-end checkpoints
    val, _ = read_split(lc, "val", exclude_flagged=False)
    wer = corpus_wer([t for _, t, _ in val], transcribe_all(model, val, cfg))
    res = {"checkpoint_step": ck["step"], "logged_val_wer": ck.get("val_wer"), "n_utts": len(val), "reload_val_wer": wer,
           "reload_reproduces_logged": ck.get("val_wer") is not None and abs(wer - ck["val_wer"]) < 1e-6}
    json.dump(res, open(out / "reload.json", "w"), indent=2)
    print(json.dumps(res), flush=True)
    return res


# --- val controls (evaluation only, whisper_lora_array_2k) --------------------------------------

def control_modes(m, anchor=0):
    """normal, h0 copied into all inputs, then h0 copied into each other input k (k = M-1 is the
    delay-and-sum token in whisper_lora_array_das_2k). With anchor a != 0 (whisper_lora_array_dasanchor_2k):
    the anchor copied into hydrophones 1..3 together and one at a time, and h0 copied into the anchor."""
    if anchor == 0:
        return ["normal", "copy_h0_all"] + [f"copy_h0_to_{k}" for k in range(1, m)]
    hyd = list(range(1, anchor))                 # hydrophones 1.. before the anchor; extra sources after it
    return (["normal", f"copy_{anchor}_to_{''.join(map(str, hyd))}"] + [f"copy_{anchor}_to_{k}" for k in hyd]
            + [f"copy_{anchor}_to_{k}" for k in range(anchor + 1, m)] + [f"copy_0_to_{anchor}"])


def control_modes_cbf():
    """whisper_lora_cbf_2k: normal, hydrophone 0 copied into all 4 inputs, weights frozen at initialization (1/4)."""
    return ["normal", "copy_h0_all", "weights_init"]


def control_inputs(rx, mode):
    """rx (T, M) -> a copy with hydrophone 0 copied into all channels or into one channel k, or
    (copy_{s}_to_{ks}) channel s copied into each channel listed in ks (single digits)."""
    out = rx.copy()
    if mode == "normal":
        return out
    if mode == "copy_h0_all":
        out[:] = rx[:, :1]
        return out
    if mode.startswith("copy_h0_to_") and mode[-1].isdigit() and 0 < int(mode[-1]) < rx.shape[1]:
        out[:, int(mode[-1])] = rx[:, 0]
        return out
    parts = mode.split("_")
    if (len(parts) == 4 and parts[0] == "copy" and parts[2] == "to" and parts[1].isdigit() and parts[3].isdigit()
            and all(int(c) < rx.shape[1] for c in parts[1] + parts[3]) and len(parts[1]) == 1):
        for c in parts[3]:
            out[:, int(c)] = rx[:, int(parts[1])]
        return out
    raise ValueError(f"unknown control mode {mode!r}")


class AttentionStats:
    """Mean attention (query x key over the M hydrophones) per layer and head, speech frames only."""

    def __init__(self, n_layers, heads, m):
        self.sum = np.zeros((n_layers, heads, m, m))
        self.n = 0

    def add(self, attn, n_samples, hop=160):
        k = min(n_samples // hop, attn[0].shape[0])             # frames covering the utterance
        for li, a in enumerate(attn):
            self.sum[li] += a[:k].double().sum(0).cpu().numpy()
        self.n += k

    def matrix(self):
        return (self.sum / self.n).tolist()

    def key_marginals(self):
        return (self.sum / self.n).mean(axis=2).tolist()        # mean over queries -> weight per key


def controls(cfg, lc, device):
    """best_wer.pt on val (all 200): normal, h0 copied into all / one channel, front end off; attention."""
    from src.lora import load_adapter
    out = ROOT / lc["checkpoints"]
    model = load_base(cfg, device)
    ck = load_adapter(model, out / "best_wer.pt", device, allow_frontend=True)   # LoRA; returns the checkpoint
    fe = load_frontend(ck["frontend"], device)
    val, _ = read_split(lc, "val", exclude_flagged=False)
    refs = [t for _, t, _ in val]
    res = {"checkpoint_step": ck["step"], "logged_val_wer": ck.get("val_wer"), "n_utts": len(val)}
    for mode in control_modes(fe.n_ch, fe.anchor):
        t0 = time.time()
        hyps = transcribe_all(model, [(i, t, control_inputs(rx, mode)) for i, t, rx in val], cfg, fe)
        res[mode] = corpus_wer(refs, hyps)
        print(f"{mode:14s} val WER {100 * res[mode]:.2f}%  ({time.time() - t0:.0f}s)", flush=True)
    hyps = transcribe_all(model, [(i, t, rx[:, fe.anchor].copy()) for i, t, rx in val], cfg)   # mono anchor
    res["frontend_off"] = corpus_wer(refs, hyps)
    print(f"{'frontend_off':14s} val WER {100 * res['frontend_off']:.2f}%", flush=True)
    res["reload_reproduces_logged"] = res["logged_val_wer"] is not None and abs(res["normal"] - res["logged_val_wer"]) < 1e-6
    json.dump(res, open(out / "controls.json", "w"), indent=2)

    stats = AttentionStats(fe.config["layers"], fe.config["heads"], fe.n_ch)
    rms = []
    with torch.no_grad():
        for _, _, rx in val:
            sa = fe.anchor if fe.config.get("shared_norm") else None
            mels = multichannel_log_mel((rx.astype(np.float32) / 32768.0).T, shared_anchor=sa).to(device)
            y = fe(mels[None], record=True)[0]
            stats.add(fe.last_attn, len(rx))
            k = len(rx) // 160
            rms.append(float((y - mels[fe.anchor])[:, :k].pow(2).mean().sqrt()))
    att = {"note": f"mean softmax weight per (layer, head, query hydrophone, key hydrophone) over val speech frames; "
                   "key_marginals = mean over queries. Attention shows what the front end mixes, not how much the "
                   f"final input relies on each input (residual on input {fe.anchor}'s log-mel + mean pool); see controls.json. "
                   f"Inputs 0..{fe.n_ch - 1} = hydrophones, then any appended input (delay_and_sum).",
           "frames": stats.n, "matrix": stats.matrix(), "key_marginals": stats.key_marginals(),
           "residual_rms_log_mel_units": float(np.mean(rms))}
    json.dump(att, open(out / "attention.json", "w"), indent=2)
    if isinstance(fe, ArrayFrontEndV2):         # gate + selection weights per source, overall and by SNR
        st = {"checkpoint_step": ck["step"], **frontend_stats(fe, val, val_snrs(lc), device)}
        json.dump(st, open(out / "frontend_stats.json", "w"), indent=2)
        print("frontend stats:", json.dumps(st), flush=True)
    print(json.dumps({k: res[k] for k in ["checkpoint_step", "logged_val_wer", "reload_reproduces_logged"]}), flush=True)
    print(f"attention key marginals (layer, head -> inputs 0..{fe.n_ch - 1}):", np.round(stats.key_marginals(), 3).tolist(), flush=True)
    return res


def plot_curves(log_path, fig_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(csv.DictReader(open(log_path)))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    tr = [(int(r["step"]), float(r["train_loss"])) for r in rows if r["train_loss"]]
    vl = [(int(r["step"]), float(r["val_loss"])) for r in rows]
    if tr:
        ax[0].plot(*zip(*tr), label="train")
    ax[0].plot(*zip(*vl), marker="o", label="val")
    ax[0].set(xlabel="step", ylabel="token cross-entropy", title="loss")
    ax[0].legend()
    vw = [(int(r["step"]), 100 * float(r["val_wer"])) for r in rows]
    ax[1].plot(*zip(*vw), marker="o")
    ax[1].set(xlabel="step", ylabel="WER (%)", title=f"val WER (n={rows[0]['val_wer_n']}; step 0 = adapter off)")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default=ROOT / "configs/data.yaml")
    ap.add_argument("--fairness", action="store_true")
    ap.add_argument("--controls", action="store_true", help="array front end: val controls + attention (best_wer.pt)")
    ap.add_argument("--frontend-stats", action="store_true", help="array v2: gate + selection weights (best_wer.pt)")
    ap.add_argument("--reload-check", action="store_true", help="adapter-only best_wer.pt: reload, val WER vs logged")
    ap.add_argument("--probe", default=None, help="comma-separated batch sizes")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--train-limit", type=int, default=None)
    ap.add_argument("--stop-at", default=None, help="local time 'YYYY-MM-DD HH:MM'")
    ap.add_argument("--tag", default="", help="subdirectory of the checkpoint dir (pilots)")
    ap.add_argument("--section", default="whisper_lora",
                    help="config section; any section other than whisper_lora is merged over whisper_lora")
    ap.add_argument("--set", action="append", default=[], help="override a config key=value (yaml)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    lc = {**cfg["whisper_lora"], **(cfg[a.section] if a.section != "whisper_lora" else {})}
    for kv in a.set:
        k, v = kv.split("=", 1)
        lc[k] = yaml.safe_load(v)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.controls:
        return controls_cbf(cfg, lc, device) if frontend_kind(lc) == "cbf" else controls(cfg, lc, device)
    if a.frontend_stats:
        return frontend_stats_cli(cfg, lc, device)
    if a.reload_check:
        sys.exit(0 if reload_check(cfg, lc, device)["reload_reproduces_logged"] else 1)
    if a.fairness:
        sys.exit(0 if fairness(cfg, lc, device)["pass"] else 1)
    if a.probe:
        return probe(cfg, lc, device, [int(s) for s in a.probe.split(",")])
    stop_at = datetime.strptime(a.stop_at, "%Y-%m-%d %H:%M") if a.stop_at else None
    cutoff = datetime.strptime(lc["training_cutoff"], "%Y-%m-%d %H:%M")
    if stop_at is None or stop_at > cutoff:
        stop_at = cutoff
    if datetime.now() >= cutoff:
        sys.exit(f"training cutoff {cutoff} has passed; not starting")
    print(f"whisper_lora: {json.dumps({k: v for k, v in lc.items()})}\nstop at {stop_at}", flush=True)
    train(cfg, lc, device, stop_at, a.max_steps, a.tag, a.train_limit)


if __name__ == "__main__":
    main()
