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

from src.lora import adapter_state, apply_lora, set_lora_enabled  # noqa: E402
from src.metrics import corpus_wer  # noqa: E402

LOG_FIELDS = ["step", "epoch", "train_loss", "val_loss", "val_wer", "val_wer_n", "lr", "batch_size",
              "n_train", "seconds", "gpu_max_gib"]


# --- data ------------------------------------------------------------------------------------

def read_split(lc, split, exclude_flagged):
    """[(id, transcript, rx hydrophone int16)] in metadata order; (items, excluded ids)."""
    d = ROOT / lc["data_root"] / split
    with open(d / "metadata.csv", newline="") as f:
        meta = list(csv.DictReader(f))
    excluded = [m["id"] for m in meta if exclude_flagged and m["align_fail"] == "True"]
    keep = [m for m in meta if m["id"] not in set(excluded)]
    h = lc["hydrophone"]
    from concurrent.futures import ThreadPoolExecutor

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


def batch_tensors(batch, tok, fs, rng, p_ts, device):
    """Log-mels (B, 80, 3000) per example (Whisper's own per-utterance clamp) and padded tokens."""
    import whisper

    mels, seqs = [], []
    for _, text, rx in batch:
        a = torch.from_numpy(rx.astype(np.float32) / 32768.0).to(device)
        mels.append(whisper.log_mel_spectrogram(whisper.pad_or_trim(a)))
        seqs.append(target_tokens(tok, text, len(rx), fs, rng.random() < p_ts))
    L = max(len(s) for s in seqs)
    inp = torch.full((len(seqs), L - 1), tok.eot, dtype=torch.long)
    tgt = torch.full((len(seqs), L - 1), -100, dtype=torch.long)
    for i, s in enumerate(seqs):
        inp[i, : len(s) - 1] = torch.tensor(s[:-1])
        tgt[i, : len(s) - 1] = torch.tensor(s[1:])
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


def loss_fn(model, mel, inp, tgt, amp):
    with torch.autocast("cuda", dtype=amp, enabled=mel.is_cuda):
        logits = model(mel, inp)
    return torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), tgt, ignore_index=-100)


def transcribe_all(model, items, cfg):
    """Exactly src/asr.py's call (fixed CLAUDE.md settings), on this model instance."""
    wc = cfg["whisper"]
    model.eval()
    out = []
    for _, _, rx in items:
        r = model.transcribe(rx.astype(np.float32) / 32768.0, temperature=wc["temperature"],
                             language=wc["language"], condition_on_previous_text=wc["condition_on_previous_text"],
                             fp16=next(model.parameters()).is_cuda)
        out.append(r["text"])
    return out


@torch.no_grad()
def val_loss(model, items, tok, cfg, lc, device, amp):
    model.eval()
    rng = np.random.default_rng(lc["seed"])       # fixed token formats, comparable across evals
    tot, n = 0.0, 0
    for i in range(0, len(items), lc["batch_size"]):
        mel, inp, tgt = batch_tensors(items[i:i + lc["batch_size"]], tok, cfg["audio"]["fs"], rng,
                                      lc["p_timestamps"], device)
        k = int((tgt != -100).sum())
        tot += float(loss_fn(model, mel, inp, tgt, amp)) * k
        n += k
    return tot / n


def _save(obj, path):
    tmp = path.with_name(path.name + ".partial")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# --- modes -----------------------------------------------------------------------------------

def fairness(cfg, lc, device):
    """Adapter disabled (and a fresh, zero-B adapter enabled) vs the raw val reference."""
    ref = {r["condition"]: r for r in csv.DictReader(open(ROOT / "results" / "val_reference.csv"))}
    raw_ref = float(next(v for k, v in ref.items() if k.startswith("raw"))["wer"])
    items, _ = read_split(lc, "val", exclude_flagged=False)
    model = load_base(cfg, device)
    t0 = time.time()
    plain = transcribe_all(model, items, cfg)
    apply_lora(model, lc)
    set_lora_enabled(model, False)
    off = transcribe_all(model, items, cfg)
    set_lora_enabled(model, True)
    fresh = transcribe_all(model, items, cfg)
    refs = [t for _, t, _ in items]
    res = {"n_utts": len(items), "raw_reference_wer": raw_ref,
           "plain_model_wer": corpus_wer(refs, plain), "adapter_disabled_wer": corpus_wer(refs, off),
           "fresh_adapter_enabled_wer": corpus_wer(refs, fresh),
           "disabled_hyps_identical_to_plain": off == plain, "fresh_hyps_identical_to_plain": fresh == plain,
           "seconds": round(time.time() - t0, 1)}
    res["abs_diff_points"] = round(100 * abs(res["adapter_disabled_wer"] - raw_ref), 3)
    res["pass"] = res["abs_diff_points"] <= lc["fairness_tolerance_points"]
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
    if lc["grad_checkpointing"]:
        enable_grad_checkpointing(model)
    model.train()
    opt = torch.optim.AdamW(params, lr=lc["lr"])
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
                mel, inp, tgt = batch_tensors(items[:bs], tok, cfg["audio"]["fs"], rng, 1.0, device)
                loss = loss_fn(model, mel, inp, tgt, amp)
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
    val_refs = [t for _, t, _ in val]
    print(f"train {len(items)} (excluded {len(excluded)} flagged: {excluded}), val {len(val)}", flush=True)

    torch.manual_seed(lc["seed"])
    model = load_base(cfg, device)
    params = apply_lora(model, lc)
    n_lora = sum(p.numel() for p in params)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"LoRA trainable parameters: {n_lora:,} of {n_all:,} ({100 * n_lora / n_all:.2f}%)", flush=True)
    if lc["grad_checkpointing"]:
        enable_grad_checkpointing(model)
    amp = getattr(torch, lc["amp_dtype"])
    opt = torch.optim.AdamW(params, lr=lc["lr"], weight_decay=lc["weight_decay"])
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
        opt.load_state_dict(ck["optimizer"])
        step, best_wer, t_used = ck["step"], ck["best_wer"], ck["seconds"]
        print(f"resumed from {latest}: step {step}, best val WER {best_wer:.4f}", flush=True)

    new_log = not log_path.exists()
    flog = open(log_path, "a", newline="")
    w = csv.DictWriter(flog, fieldnames=LOG_FIELDS)
    if new_log:
        w.writeheader()

    def evaluate(step, epoch, train_loss, t0):
        vl = val_loss(model, val, tok, cfg, lc, device, amp)
        hyps = transcribe_all(model, val, cfg)
        wer = corpus_wer(val_refs, hyps)
        row = {"step": step, "epoch": round(epoch, 3), "train_loss": train_loss, "val_loss": round(vl, 5),
               "val_wer": round(wer, 6), "val_wer_n": len(val), "lr": lr_at(step), "batch_size": bs,
               "n_train": len(items), "seconds": round(t_used + time.time() - t0, 1),
               "gpu_max_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else ""}
        w.writerow(row)
        flog.flush()
        model.train()
        return wer, vl

    def state(step):
        return {"adapter": adapter_state(model), "lora_config": {k: lc[k] for k in
                ("r", "alpha", "dropout", "parts", "attn_targets", "mlp")},
                "whisper_model": cfg["whisper"]["model"], "step": step}

    t0 = time.time()
    if step == 0:
        wer, vl = evaluate(0, 0.0, "", t0)          # step 0 = base model (adapter B = 0)
        print(f"step 0: val loss {vl:.4f}, val WER {100 * wer:.2f}%", flush=True)
    model.train()
    losses = []
    while step < total:
        epoch, k = divmod(step, steps_per_epoch)
        order = np.random.default_rng([lc["seed"], epoch]).permutation(len(items))
        rng = np.random.default_rng([lc["seed"], epoch, k])
        batch = [items[i] for i in order[k * bs:(k + 1) * bs]]
        mel, inp, tgt = batch_tensors(batch, tok, fs, rng, lc["p_timestamps"], device)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        loss = loss_fn(model, mel, inp, tgt, amp)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, lc["grad_clip"])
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
