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

LOG_FIELDS = ["epoch", "train_loss", "val_loss", "val_wer", "val_wer_n", "lr", "batch_size", "n_train", "seconds"]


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


def crop_pair(rx, clean, n, rng):
    """Same random offset in rx and clean; zero-pad both to n if shorter."""
    if len(rx) < n:
        pad = n - len(rx)
        return np.pad(rx, (0, pad)), np.pad(clean, (0, pad))
    s = int(rng.integers(0, len(rx) - n + 1))
    return rx[s:s + n], clean[s:s + n]


# --- data ------------------------------------------------------------------------------------

def load_split(cfg, data_root, split):
    """[(id, transcript, rx hydrophone int16, clean int16)] sorted by id, held in RAM."""
    h = cfg["train"]["hydrophone"]
    d = Path(data_root) / split
    with open(d / "metadata.csv", newline="") as f:
        meta = sorted(csv.DictReader(f), key=lambda m: m["id"])
    out = []
    for m in meta:
        rx = sf.read(d / m["rx_path"], dtype="int16")[0][:, h].copy()
        clean = sf.read(d / m["clean_path"], dtype="int16")[0]
        if len(rx) != len(clean):
            raise ValueError(f"{m['id']}: rx {len(rx)} vs clean {len(clean)} samples")
        out.append((m["id"], m["transcript"], rx, clean))
    return out


def _f32(x):
    return x.astype(np.float32) / 32768.0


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

    def forward(self, x):
        y = self.inner(x)
        rx = x.float().pow(2).mean(-1, keepdim=True).sqrt()
        ry = y.float().pow(2).mean(-1, keepdim=True).sqrt()
        return y * (rx / (ry + self.eps)).to(y.dtype)


def pretrained_model(cfg):
    from denoiser import pretrained
    return getattr(pretrained, cfg["baselines"]["demucs_model"])()


def enhance_full(model, x, device):
    """One full utterance (float numpy) through the model; same length out."""
    with torch.no_grad():
        y = model(torch.from_numpy(np.asarray(x, dtype=np.float32))[None, None].to(device))[0, 0]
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


def train(cfg, data_root, max_epochs=None, stop_at=None, model_fn=None, asr=None, device=None):
    """Train (or resume) until max_epochs or the wall-clock stop_at (datetime). Returns best.pt path."""
    tc, fs = cfg["train"], cfg["audio"]["fs"]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    max_epochs = max_epochs or tc["max_epochs"]
    base = (model_fn or (lambda: pretrained_model(cfg)))().to(device)
    model = LevelTied(base)                          # checkpoints store base (plain demucs) weights
    for p in model.parameters():
        p.requires_grad_(True)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {n_params:,} (full fine-tuning)", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=tc["lr"])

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
        print(f"resumed from {ck / 'latest.pt'} at epoch {start} (best val {best:.4f})", flush=True)
    elif log.exists():
        log.unlink()                                  # fresh run: old log belongs to a deleted run

    train_items = load_split(cfg, data_root, "train")
    val_items = load_split(cfg, data_root, "val")
    vb = val_batches(cfg, data_root, val_items)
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
            vl = []
            for x, y in vb:
                with _autocast(device, tc):
                    est = model(x.to(device)[:, None])[:, 0]
                vl.append(mrstft_loss(est, y.to(device), tc).item() * len(x))
            val_loss = sum(vl) / sum(len(x) for x, _ in vb)
        val_wer = ""
        if epoch % tc["val_wer_every"] == 0:      # includes epoch 0
            if asr is None:
                from src.asr import transcribe
                asr = lambda its: transcribe([a for _, a in its], cfg)
            hyps = asr([(i, enhance_full(model, _f32(rx), device)) for i, _, rx, _ in wsub])
            val_wer = round(corpus_wer([t for _, t, _, _ in wsub], hyps), 6)
        return round(val_loss, 6), val_wer

    def log_row(epoch, train_loss, val_loss, val_wer, t0):
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_wer": val_wer,
               "val_wer_n": len(wsub) if val_wer != "" else "",
               "lr": tc["lr"], "batch_size": tc["batch_size"], "n_train": len(train_items),
               "seconds": round(time.time() - t0, 1)}
        new = not log.exists()
        with open(log, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        return row

    if start == 1:          # fresh run: epoch 0 = the initial (zero-shot) model, the fallback reference
        t0 = time.time()
        vl0, vw0 = validate(0)
        log_row(0, "", vl0, vw0, t0)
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
        losses = []
        for x, y in _batches(items, crops, tc["batch_size"]):
            x, y = x.to(device), y.to(device)
            with _autocast(device, tc):
                est = model(x[:, None])[:, 0]
            loss = mrstft_loss(est, y, tc)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        val_loss, val_wer = validate(epoch)
        log_row(epoch, round(float(np.mean(losses)), 6), val_loss, val_wer, t0)
        improved = val_loss < best
        best = min(best, val_loss)
        improved_wer = val_wer != "" and val_wer < best_wer
        if improved_wer:
            best_wer = val_wer
        state = {"model": base.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "best_val": best,
                 "best_wer": best_wer, "best_wer_n": best_wer_n, "n_params": n_params}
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
    a.set_title("MR-STFT magnitude loss", fontsize=9.5, loc="left")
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
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.batch_size:
        cfg["train"]["batch_size"] = a.batch_size
    stop = None
    if a.stop_at:
        hh, mm = map(int, a.stop_at.split(":"))
        stop = dt.datetime.now().replace(hour=hh, minute=mm, second=0, microsecond=0)
    train(cfg, Path(a.data or ROOT / cfg["paths"]["processed"]), a.max_epochs, stop)
    plot_curves(ROOT / cfg["train"]["log"], ROOT / cfg["train"]["curves"], val_references())


if __name__ == "__main__":
    main()
