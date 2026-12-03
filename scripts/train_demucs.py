"""Block 3: full fine-tuning of the released dns64 Demucs on the train split (hydrophone 0 -> clean).

Loss: multi-resolution STFT magnitude only (spectral convergence + L1 log magnitude, FFT 512/1024/2048,
hops 128/256/512, Hann), no waveform term (carrier phase drift; CLAUDE.md Training notes). Estimate and
target are RMS-normalized per crop first (train.loss_rms_normalize), because the received level differs
from the clean level by the channel gain, the SNR and rx_gain; every metric is scale-invariant.
Adam, mixed precision. Each epoch: train/val loss -> train.log, latest.pt, best.pt (lowest val loss) and
best_wer.pt (lowest val WER; restarts when the WER subset size changes);
every val_wer_every epochs, WER on a fixed val subset. Resumes from latest.pt. Test sets are never read.

  python scripts/train_demucs.py --stop-at 21:30
"""
import argparse
import csv
import datetime as dt
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import corpus_wer  # noqa: E402

LOG_FIELDS = ["epoch", "train_loss", "val_loss", "val_wer", "val_wer_n", "lr", "batch_size", "n_train", "seconds",
              "train_asr", "train_stft", "val_asr", "val_stft", "amp_skips",   # P1a (blank for STFT only)
              "film_dev"]                                  # P1b: mean |gamma-1|+|beta| on val (blank without FiLM)


def section_config(cfg, section):
    """cfg with cfg["train"] = train merged with cfg[section] (e.g. train_asr); the input is not changed."""
    if section == "train":
        return cfg
    import copy
    out = copy.deepcopy(cfg)
    out["train"] = {**out["train"], **out[section]}
    return out


# --- loss and crops --------------------------------------------------------------------------

def mrstft_loss(est, ref, tc, eps=1e-7):
    """Sum over resolutions of spectral convergence + mean |log|S_ref| - log|S_est||. est, ref: (B, T)."""
    est, ref = est.float(), ref.float()
    if tc["loss_rms_normalize"]:
        est = est / (est.pow(2).mean(-1, keepdim=True).sqrt() + eps)
        ref = ref / (ref.pow(2).mean(-1, keepdim=True).sqrt() + eps)
    total = est.new_zeros(())
    for n_fft, hop in zip(tc["stft_fft"], tc["stft_hop"]):
        win = torch.hann_window(n_fft, device=est.device)
        S_e = torch.stft(est, n_fft, hop, n_fft, win, return_complex=True).abs()
        S_r = torch.stft(ref, n_fft, hop, n_fft, win, return_complex=True).abs()
        sc = torch.linalg.norm(S_r - S_e, dim=(-2, -1)) / (torch.linalg.norm(S_r, dim=(-2, -1)) + eps)
        mag = torch.mean(torch.abs(torch.log(S_r.clamp_min(eps)) - torch.log(S_e.clamp_min(eps))))
        total = total + sc.mean() + mag
    return total


def loss_terms(est, ref, tc, asr_loss=None):
    """(total, L_ASR or None, L_STFT), all float32 and outside autocast.

    total = L_ASR + asr_lambda * L_STFT when tc has asr_lambda (P1a), else L_STFT."""
    with torch.autocast(est.device.type, enabled=False):
        est, ref = est.float(), ref.float()
        stft = mrstft_loss(est, ref, tc)
        if tc.get("asr_lambda") is None:
            return stft, None, stft
        a = asr_loss(est, ref).float()
        return a + tc["asr_lambda"] * stft, a, stft


def scaler_step(scaler, opt, loss):
    """Backward + optimizer step through a GradScaler; True if the step was skipped (inf/nan grads)."""
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    before = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    return scaler.is_enabled() and scaler.get_scale() < before


def scaler_step_accum(scaler, opt, loss_of, n, micro):
    """One optimizer step over a batch of n examples in micro-batches of <= micro (P3a, 8 GB GPU).

    loss_of(slice) -> (loss, L_ASR or None, L_STFT), each a mean over that slice. Each micro loss is
    weighted by its share of the batch, so the accumulated gradient is the full batch's (the losses
    are per-example means; Demucs has no batch-dependent layers). Returns (skipped, weighted means)."""
    opt.zero_grad(set_to_none=True)
    tot = [0.0, None, 0.0]
    for i in range(0, n, micro):
        sl = slice(i, min(i + micro, n))
        w = (sl.stop - sl.start) / n
        loss, a, st = loss_of(sl)
        scaler.scale(loss * w).backward()
        tot[0] = tot[0] + loss.detach() * w
        tot[1] = None if a is None else (0.0 if tot[1] is None else tot[1]) + a.detach() * w
        tot[2] = tot[2] + st.detach() * w
    before = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    return scaler.is_enabled() and scaler.get_scale() < before, tuple(tot)


def widen_first_conv(model, m):
    """P3a: Demucs with m input channels. The first conv's weights are copied to every channel and
    divided by m, so the widened conv sees the channel mean (identical channels -> the mono model)."""
    conv = model.encoder[0][0]
    new = torch.nn.Conv1d(m, conv.out_channels, conv.kernel_size, conv.stride).to(conv.weight.device)
    with torch.no_grad():
        new.weight.copy_(conv.weight.repeat(1, m, 1) / m)
        new.bias.copy_(conv.bias)
    model.encoder[0][0] = new
    model.chin = m
    return model


def crop_pair(rx, clean, n, rng):
    """Same random offset in rx and clean; zero-pad both to n if shorter."""
    if len(rx) < n:
        pad = n - len(rx)
        return np.pad(rx, [(0, pad)] + [(0, 0)] * (rx.ndim - 1)), np.pad(clean, (0, pad))
    s = int(rng.integers(0, len(rx) - n + 1))
    return rx[s:s + n], clean[s:s + n]


# --- data ------------------------------------------------------------------------------------

def load_split(cfg, data_root, split):
    """[(id, transcript, rx hydrophone int16, clean int16)] sorted by id, held in RAM.

    P3a: train.hydrophones (list) gives rx as (T, M) instead of train.hydrophone's (T,);
    train.exclude_flagged drops align_fail examples."""
    tc = cfg["train"]
    h = tc["hydrophones"] if tc.get("hydrophones") else tc["hydrophone"]
    d = Path(data_root) / split
    with open(d / "metadata.csv", newline="") as f:
        meta = sorted(csv.DictReader(f), key=lambda m: m["id"])
    if tc.get("exclude_flagged"):
        meta = [m for m in meta if m["align_fail"] != "True"]
    out = []
    for m in meta:
        rx = sf.read(d / m["rx_path"], dtype="int16")[0][:, h].copy()
        clean = sf.read(d / m["clean_path"], dtype="int16")[0]
        if len(rx) != len(clean):
            raise ValueError(f"{m['id']}: rx {len(rx)} vs clean {len(clean)} samples")
        out.append((m["id"], m["transcript"], rx, clean))
    return out


def load_gaps(cfg, data_root, split):
    """{id: noise-only gap (train.hydrophone) int16} for the split (P1b FiLM conditioning)."""
    h = cfg["train"]["hydrophone"]
    d = Path(data_root) / split
    with open(d / "metadata.csv", newline="") as f:
        return {m["id"]: sf.read(d / m["gap_path"], dtype="int16")[0][:, h].copy() for m in csv.DictReader(f)}


def _gap_batches(items, gaps, bs):
    """Gap tensors aligned with _batches(items, ...); [None, ...] without gaps."""
    if gaps is None:
        return [None] * ((len(items) + bs - 1) // bs)
    return [torch.from_numpy(np.stack([_f32(gaps[it[0]]) for it in items[i:i + bs]]))
            for i in range(0, len(items), bs)]


def _f32(x):
    return x.astype(np.float32) / 32768.0


def _channels_first(x):
    """Batch (B, T) mono -> (B, 1, T); (B, T, M) all hydrophones (P3a) -> (B, M, T)."""
    return x[:, None] if x.dim() == 2 else x.transpose(1, 2)


def _batches(items, crops, bs):
    for i in range(0, len(items), bs):
        xs, ys = zip(*crops[i:i + bs])
        yield torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


def val_batches(cfg, data_root, items=None):
    """Fixed val crops (train.val_seed), so the val loss is comparable across epochs."""
    tc, fs = cfg["train"], cfg["audio"]["fs"]
    items = items if items is not None else load_split(cfg, data_root, "val")
    rng = np.random.default_rng(tc["val_seed"])
    n = int(round(tc["crop_s"] * fs))
    crops = [tuple(_f32(a) for a in crop_pair(rx, c, n, rng)) for _, _, rx, c in items]
    return list(_batches(items, crops, tc["batch_size"]))


def wer_subset(cfg, val_items):
    rng = np.random.default_rng(cfg["train"]["val_seed"])
    k = min(cfg["train"]["val_wer_n"], len(val_items))
    return [val_items[i] for i in sorted(rng.choice(len(val_items), size=k, replace=False))]


# --- model -----------------------------------------------------------------------------------

class LevelTied(torch.nn.Module):
    """Wraps a model so each output is scaled to its input's RMS: y * rms(x) / rms(y).

    The RMS-normalized loss ignores output level, so without this the level drifts without bound
    under Adam (run 1: +29 dB by epoch 10, +99 dB by epoch 35, breaking Whisper's log-mel input).
    The loss value is unchanged (it is scale-invariant); only the free level direction is removed.
    """

    def __init__(self, inner, eps=1e-8):
        super().__init__()
        self.inner, self.eps = inner, eps

    def forward(self, x, *cond):
        y = self.inner(x, *cond)
        with torch.autocast(y.device.type, enabled=False):       # float32: no fp16 under/overflow
            y = y.float()
            if x.shape[1] == 1:
                rx = x.float().pow(2).mean(-1, keepdim=True).sqrt()
            else:                    # P3a: mono output tied to the RMS over all M input channels
                rx = x.float().pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
            ry = y.pow(2).mean(-1, keepdim=True).sqrt()
            return y * (rx / (ry + self.eps))


def pretrained_model(cfg):
    from denoiser import pretrained
    return getattr(pretrained, cfg["baselines"]["demucs_model"])()


def enhance_full(model, x, device, gap=None):
    """One full utterance (float numpy) through the model; same length out. gap: FiLM models."""
    cond = [] if gap is None else [torch.from_numpy(np.asarray(gap, dtype=np.float32))[None].to(device)]
    x = torch.from_numpy(np.asarray(x, dtype=np.float32))
    x = x[None, None] if x.ndim == 1 else x.T[None]          # (T,) mono or (T, M) -> (1, M, T)
    with torch.no_grad():
        y = model(x.to(device), *cond)[0, 0]
    return y.float().cpu().numpy()


def _autocast(device, tc):
    if device == "cuda":
        return torch.autocast("cuda", dtype=getattr(torch, tc["amp_dtype"]))
    import contextlib
    return contextlib.nullcontext()


def _save(obj, path):
    tmp = path.with_name(path.name + ".partial")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def asr_feature_loss(cfg, device):
    """P1a L_ASR on the evaluator's own (shared) Whisper model, frozen."""
    from src.asr import whisper_model
    from src.asr_loss import WhisperFeatureLoss
    tc = cfg["train"]
    rms = 10 ** (cfg["clean_target"]["target_rms_dbfs"] / 20)
    amp = getattr(torch, tc["amp_dtype"]) if device == "cuda" else None
    return WhisperFeatureLoss(whisper_model(cfg), target_rms=rms, amp_dtype=amp)


def train(cfg, data_root, max_epochs=None, stop_at=None, model_fn=None, asr=None, device=None,
          asr_loss=None, train_subset=None):
    """Train (or resume) until max_epochs or the wall-clock stop_at (datetime). Returns best.pt path.

    asr_loss: callable(est, ref) for tc["asr_lambda"] runs (default: frozen Whisper features).
    train_subset: use only N train utterances (seeded choice; pilots)."""
    tc, fs = cfg["train"], cfg["audio"]["fs"]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    max_epochs = max_epochs or tc["max_epochs"]
    use_film = bool(tc.get("film"))
    if model_fn is None and use_film:
        from src.film import film_model
        model_fn = lambda: film_model(cfg)
    base = (model_fn or (lambda: pretrained_model(cfg)))().to(device)
    n_hyd = len(tc.get("hydrophones") or [])
    if n_hyd > 1 and getattr(base, "chin", 1) != n_hyd:     # P3a: all M hydrophones in
        n_before = sum(p.numel() for p in base.parameters())
        widen_first_conv(base, n_hyd)
        print(f"P3a: first conv widened to {n_hyd} input channels (pretrained weights copied / {n_hyd}): "
              f"{n_before:,} -> {sum(p.numel() for p in base.parameters()):,} parameters", flush=True)
    model = LevelTied(base)                          # checkpoints store base (plain demucs) weights
    for p in model.parameters():
        p.requires_grad_(True)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {n_params:,} (full fine-tuning)", flush=True)
    if use_film:                 # P1b: new (noise encoder + FiLM) parameters at their own lr
        new = {id(p) for p in base.new_parameters()}
        opt = torch.optim.Adam([
            {"params": [p for p in model.parameters() if id(p) not in new], "lr": tc["lr"]},
            {"params": base.new_parameters(), "lr": tc["film_lr"]}])
        print(f"FiLM: {sum(p.numel() for p in base.new_parameters()):,} extra parameters "
              f"(noise encoder + gamma/beta, lr {tc['film_lr']})", flush=True)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=tc["lr"])
    use_asr = tc.get("asr_lambda") is not None
    if use_asr and asr_loss is None:
        asr_loss = asr_feature_loss(cfg, device)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda" and tc["amp_dtype"] == "float16")
    if use_asr:
        print(f"loss: L_ASR (frozen Whisper {cfg['whisper']['model']} encoder) + {tc['asr_lambda']} * L_STFT; "
              f"amp {tc['amp_dtype']}, GradScaler {'on' if scaler.is_enabled() else 'off'}", flush=True)

    ck = Path(tc["checkpoints"])
    if not ck.is_absolute():
        ck = ROOT / ck
    ck.mkdir(parents=True, exist_ok=True)
    log = Path(tc["log"]) if Path(tc["log"]).is_absolute() else ROOT / tc["log"]
    start, best, best_wer, best_wer_n = 1, float("inf"), float("inf"), None
    if (ck / "latest.pt").exists():
        state = torch.load(ck / "latest.pt", map_location=device, weights_only=False)
        base.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start, best = state["epoch"] + 1, state["best_val"]
        best_wer, best_wer_n = state.get("best_wer", float("inf")), state.get("best_wer_n")
        if "scaler" in state:
            scaler.load_state_dict(state["scaler"])
        print(f"resumed from {ck / 'latest.pt'} at epoch {start} (best val {best:.4f})", flush=True)
    elif log.exists():
        log.unlink()                                  # fresh run: old log belongs to a deleted run

    train_items = load_split(cfg, data_root, "train")
    if train_subset:
        keep = np.random.default_rng(cfg["seed"]).permutation(len(train_items))[:train_subset]
        train_items = [train_items[i] for i in sorted(keep)]
    val_items = load_split(cfg, data_root, "val")
    vb = val_batches(cfg, data_root, val_items)
    train_gaps = load_gaps(cfg, data_root, "train") if use_film else None
    val_gaps = load_gaps(cfg, data_root, "val") if use_film else None
    vg = _gap_batches(val_items, val_gaps, tc["batch_size"])
    cond = lambda g: [] if g is None else [g.to(device)]
    wsub = wer_subset(cfg, val_items)
    if best_wer_n != len(wsub):                   # WERs on different subsets are not comparable
        if best_wer_n is not None:
            print(f"val WER subset changed {best_wer_n} -> {len(wsub)}: best_wer.pt restarts", flush=True)
        best_wer, best_wer_n = float("inf"), len(wsub)
    n = int(round(tc["crop_s"] * fs))
    print(f"train {len(train_items)} utterances, val {len(val_items)} (WER subset {len(wsub)}), "
          f"crop {tc['crop_s']} s, batch {tc['batch_size']}, device {device}", flush=True)

    def validate(epoch):
        nonlocal asr
        model.eval()
        with torch.no_grad():
            sums, n_val, devs = np.zeros(3), sum(len(x) for x, _ in vb), []
            for (x, y), g in zip(vb, vg):
                with _autocast(device, tc):
                    est = model(_channels_first(x.to(device)), *cond(g))[:, 0]
                if use_film:
                    devs.append(base.last_film_dev)
                terms = loss_terms(est, y.to(device), tc, asr_loss)
                sums += [0.0 if t is None else t.item() * len(x) for t in terms]
            val_loss, val_asr, val_stft = sums / n_val
        val_wer = ""
        if epoch % tc["val_wer_every"] == 0:      # includes epoch 0
            if asr is None:
                from src.asr import transcribe
                asr = lambda its: transcribe([a for _, a in its], cfg)
            hyps = asr([(i, enhance_full(model, _f32(rx), device, _f32(val_gaps[i]) if use_film else None))
                        for i, _, rx, _ in wsub])
            val_wer = round(corpus_wer([t for _, t, _, _ in wsub], hyps), 6)
        comps = {"val_asr": round(val_asr, 6), "val_stft": round(val_stft, 6)} if use_asr else {}
        if use_film:
            comps["film_dev"] = round(float(np.mean(devs)), 7)
        return round(val_loss, 6), val_wer, comps

    def log_row(epoch, train_loss, val_loss, val_wer, t0, extra=None):
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_wer": val_wer,
               "val_wer_n": len(wsub) if val_wer != "" else "",
               "lr": tc["lr"], "batch_size": tc["batch_size"], "n_train": len(train_items),
               "seconds": round(time.time() - t0, 1)} | (extra or {})
        new = not log.exists()
        with open(log, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        return row

    if start == 1:          # fresh run: epoch 0 = the initial (zero-shot) model, the fallback reference
        t0 = time.time()
        vl0, vw0, c0 = validate(0)
        log_row(0, "", vl0, vw0, t0, c0)
        print(f"epoch 0 (initial model): val {vl0:.4f}  val WER {100 * vw0:.1f}%", flush=True)

    for epoch in range(start, max_epochs + 1):
        if stop_at is not None and dt.datetime.now() >= stop_at:
            print(f"stop time {stop_at:%H:%M} reached before epoch {epoch}", flush=True)
            break
        t0 = time.time()
        model.train()
        rng = np.random.default_rng([cfg["seed"], epoch])          # new crops every epoch, resumable
        order = rng.permutation(len(train_items))
        items = [train_items[i] for i in order]
        crops = [tuple(_f32(a) for a in crop_pair(rx, c, n, rng)) for _, _, rx, c in items]
        losses, comps, skips = [], [], 0
        for (x, y), g in zip(_batches(items, crops, tc["batch_size"]),
                             _gap_batches(items, train_gaps, tc["batch_size"])):
            x, y = x.to(device), y.to(device)
            micro = tc.get("micro_batch")
            if micro and micro < len(x):       # P3a: gradient accumulation to the full batch size
                def loss_of(sl, x=x, y=y, g=g):
                    with _autocast(device, tc):
                        est = model(_channels_first(x[sl]), *cond(None if g is None else g[sl]))[:, 0]
                    return loss_terms(est, y[sl], tc, asr_loss)
                skipped, (loss, a, st) = scaler_step_accum(scaler, opt, loss_of, n=len(x), micro=micro)
            else:
                with _autocast(device, tc):
                    est = model(_channels_first(x), *cond(g))[:, 0]
                loss, a, st = loss_terms(est, y, tc, asr_loss)
                skipped = scaler_step(scaler, opt, loss)
            skips += int(skipped)
            if not skipped:                                    # an inf/nan loss would poison the mean
                losses.append(loss.item())
                comps.append((a.item() if a is not None else 0.0, st.item()))
        val_loss, val_wer, vcomp = validate(epoch)
        extra = vcomp | ({"train_asr": round(float(np.mean([c[0] for c in comps])), 6),
                          "train_stft": round(float(np.mean([c[1] for c in comps])), 6),
                          "amp_skips": skips} if use_asr else {})
        if skips:
            print(f"  GradScaler skipped {skips} step(s) (inf/nan gradients) in epoch {epoch}", flush=True)
        log_row(epoch, round(float(np.mean(losses)), 6), val_loss, val_wer, t0, extra)
        improved = val_loss < best
        best = min(best, val_loss)
        improved_wer = val_wer != "" and val_wer < best_wer
        if improved_wer:
            best_wer = val_wer
        state = {"model": base.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "best_val": best,
                 "best_wer": best_wer, "best_wer_n": best_wer_n, "n_params": n_params,
                 "scaler": scaler.state_dict(), "train_cfg": tc}
        _save(state, ck / "latest.pt")
        if improved:
            _save(state, ck / "best.pt")
        if improved_wer:
            _save(state, ck / "best_wer.pt")
        print(f"epoch {epoch}: train {np.mean(losses):.4f}  val {val_loss:.4f}"
              f"{'  val WER ' + f'{100 * val_wer:.1f}% (n={len(wsub)})' if val_wer != '' else ''}"
              f"{'  *best loss*' if improved else ''}{'  *best WER*' if improved_wer else ''}"
              f"  ({time.time() - t0:.1f} s)", flush=True)
    return ck / "best.pt"


def wer_title(rows):
    """Panel title naming the val subset size actually logged (val_wer_n)."""
    ns = sorted({r["val_wer_n"] for r in rows if r.get("val_wer", "") != "" and r.get("val_wer_n", "")}, key=int)
    n = "/".join(ns) if ns else "?"
    return f"val WER (%), {n} val utterances (epoch 0 = zero-shot)"


def plot_curves(log_path, fig_path, references=None):
    """references: optional {label: WER fraction} drawn as dashed neutral lines on the WER panel."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(csv.DictReader(open(log_path)))
    ep = [int(r["epoch"]) for r in rows]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4), constrained_layout=True)
    tr = [(int(r["epoch"]), float(r["train_loss"])) for r in rows if r["train_loss"] != ""]
    if tr:
        a.plot(*zip(*tr), color="#2a78d6", lw=2, label="train")
    a.plot(ep, [float(r["val_loss"]) for r in rows], color="#eb6834", lw=2, label="val (fixed crops; epoch 0 = zero-shot)")
    asr_run = any(r.get("val_asr", "") not in ("", None) for r in rows)
    a.set_title("L_ASR + λ·L_STFT (total)" if asr_run else "MR-STFT magnitude loss", fontsize=9.5, loc="left")
    a.legend(frameon=False, fontsize=8)
    w = [(int(r["epoch"]), 100 * float(r["val_wer"])) for r in rows if r["val_wer"] != ""]
    if w:
        b.plot(*zip(*w), color="#eb6834", lw=2, marker="o", ms=5, mec="white", mew=1.5)
    for label, v in (references or {}).items():
        b.axhline(100 * v, color="#52514e", lw=1.2, ls="--")
        b.annotate(label, (1, 100 * v), xycoords=("axes fraction", "data"), xytext=(0, 3),
                   textcoords="offset points", ha="right", va="bottom", fontsize=8, color="#52514e")
    b.set_title(wer_title(rows), fontsize=9.5, loc="left")
    for ax in (a, b):
        ax.set_xlabel("epoch", fontsize=8.5, color="#52514e")
        ax.tick_params(labelsize=8, colors="#52514e")
        ax.grid(axis="y", color="#e8e7e3", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)


def val_references(path=ROOT / "results" / "val_reference.csv"):
    """Raw (no enhancement) val WER for the curves figure, if results/val_reference.csv exists."""
    if not Path(path).exists():
        return {}
    rows = {r["condition"]: float(r["wer"]) for r in csv.DictReader(open(path))}
    return {f"raw, no enhancement ({100 * v:.1f}%)": v for k, v in rows.items() if k.startswith("raw")}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=ROOT / "configs" / "data.yaml")
    ap.add_argument("--data", default=None, help="dataset root (default: paths.processed)")
    ap.add_argument("--stop-at", default=None, help="local wall-clock HH:MM: no new epoch after this")
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None, help="override train.batch_size")
    ap.add_argument("--section", default="train", help="config section merged over train (e.g. train_asr)")
    ap.add_argument("--asr-lambda", type=float, default=None, help="override asr_lambda (P1a pilots)")
    ap.add_argument("--train-subset", type=int, default=None, help="use N train utterances (pilots)")
    ap.add_argument("--val-wer-n", type=int, default=None)
    ap.add_argument("--val-wer-every", type=int, default=None)
    ap.add_argument("--run-dir", default=None,
                    help="override checkpoints/log/curves: <run-dir>/ for checkpoints, results/train_log_<name>.csv")
    a = ap.parse_args()
    cfg = section_config(yaml.safe_load(open(a.config)), a.section)
    tc = cfg["train"]
    for key, v in (("batch_size", a.batch_size), ("asr_lambda", a.asr_lambda),
                   ("val_wer_n", a.val_wer_n), ("val_wer_every", a.val_wer_every)):
        if v is not None:
            tc[key] = v
    if a.run_dir:
        name = Path(a.run_dir).name
        tc.update(checkpoints=a.run_dir, log=f"results/train_log_{name}.csv",
                  curves=f"results/train_curves_{name}.png")
    stop = None
    if a.stop_at:
        hh, mm = map(int, a.stop_at.split(":"))
        stop = dt.datetime.now().replace(hour=hh, minute=mm, second=0, microsecond=0)
    print(f"config section {a.section}: {tc}", flush=True)
    train(cfg, Path(a.data or ROOT / cfg["paths"]["processed"]), a.max_epochs, stop, train_subset=a.train_subset)
    plot_curves(ROOT / cfg["train"]["log"], ROOT / cfg["train"]["curves"], val_references())


if __name__ == "__main__":
    main()
