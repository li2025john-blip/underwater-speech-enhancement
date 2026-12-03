"""P1a tolerance check: Whisper encoder features of a 4 s crop, trimmed position table (what the
ASR loss uses) vs. the standard 30 s pass (crop zero-padded to 30 s), on the same 200 tokens.

Also reported, for scale: (a) the same crop inside its full utterance (what the evaluator sees:
attention over the whole utterance), and (b) the clean-vs-received feature distance the loss is
trying to close. Val split only (never a test set). float32, no autocast, plus the fp16-autocast
error of the trimmed pass.

  python scripts/asr_feature_gap.py --n 30   ->  results/asr_feature_gap.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.asr_loss import encode_trimmed, log_mel  # noqa: E402

TOKEN = 320      # samples per encoder token (hop 160, conv stride 2)


def _full_pass(model, audio):
    import whisper
    mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(audio)).to(next(model.parameters()).device)
    return model.encoder(mel[None])[0]


def _rel(a, b):
    return {"rel_l2": float(torch.linalg.norm(a - b) / torch.linalg.norm(b)),
            "cos": float(torch.nn.functional.cosine_similarity(a, b, dim=-1).mean())}


@torch.no_grad()
def feature_gap(model, crop, context=None, start=0):
    """crop: 1-D float tensor. Trimmed-pass features vs the 30 s pass of the zero-padded crop
    (and, if context = the full utterance with the crop at sample `start`, vs the crop's tokens in
    the full-utterance pass, keys *_ctx)."""
    dev = next(model.parameters()).device
    crop = crop.float()
    t = encode_trimmed(model.encoder, log_mel(crop[None].to(dev)))[0]
    k = t.shape[0]
    out = {"tokens": k} | _rel(t, _full_pass(model, crop)[:k])
    if context is not None:
        s = start // TOKEN
        out |= {f"{key}_ctx": v for key, v in _rel(t, _full_pass(model, context.float())[s:s + k]).items()}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=ROOT / "configs" / "data.yaml")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out", default=ROOT / "results" / "asr_feature_gap.csv")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    import whisper
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model(cfg["whisper"]["model"], device=dev).eval()
    fs, n = cfg["audio"]["fs"], int(cfg["train"]["crop_s"] * cfg["audio"]["fs"])
    d = ROOT / cfg["paths"]["processed"] / "val"
    meta = sorted(csv.DictReader(open(d / "metadata.csv")), key=lambda m: m["id"])
    rng = np.random.default_rng(cfg["train"]["val_seed"])
    rows = []
    for i in sorted(rng.choice(len(meta), size=a.n, replace=False)):
        m = meta[i]
        clean = torch.from_numpy(sf.read(d / m["clean_path"], dtype="float32")[0])
        rx = torch.from_numpy(sf.read(d / m["rx_path"], dtype="float32")[0][:, cfg["train"]["hydrophone"]].copy())
        if len(clean) < n + TOKEN:
            continue
        start = int(rng.integers(0, (len(clean) - n) // TOKEN)) * TOKEN      # token-aligned
        crop = clean[start:start + n]
        r = {"id": m["id"], "start_s": start / fs} | feature_gap(model, crop, clean, start)
        with torch.no_grad():
            t32 = encode_trimmed(model.encoder, log_mel(crop[None].to(dev)))[0]
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                t16 = encode_trimmed(model.encoder, log_mel(crop[None].to(dev)))[0].float()
            z_rx = _full_pass(model, rx[start:start + n])[:t32.shape[0]]
            z_cl = _full_pass(model, crop)[:t32.shape[0]]
        r["rel_l2_fp16"] = _rel(t16, t32)["rel_l2"]
        r["rel_l2_clean_vs_rx"] = _rel(z_rx, z_cl)["rel_l2"]
        rows.append({k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()})
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for k in ("rel_l2", "cos", "rel_l2_ctx", "cos_ctx", "rel_l2_fp16", "rel_l2_clean_vs_rx"):
        v = np.array([r[k] for r in rows])
        print(f"{k:20s} median {np.median(v):.4f}  p90 {np.percentile(v, 90):.4f}  max {v.max():.4f}")
    print(f"{len(rows)} val crops -> {a.out}")


if __name__ == "__main__":
    main()
