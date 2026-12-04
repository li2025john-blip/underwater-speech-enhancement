"""Block 2 baselines -> {evaluation.outputs}/{method}/{split}/{id}.flac (1 channel, 16 kHz,
same length as the example), then score with scripts/evaluate.py.

  raw              hydrophone `baselines.hydrophone` of each _rx.flac, unchanged
  wiener           STFT Wiener filter, noise PSD from the example's _gap.flac (same hydrophone)
  demucs_zeroshot  released dns64 (facebookresearch/denoiser), no training
  demucs_ft_wer    fine-tuned dns64, run 2 best_wer.pt (lowest val WER)      } checkpoint paths in
  demucs_ft_loss   fine-tuned dns64, run 2 best.pt (lowest val loss)         } baselines.finetuned;
  demucs_ft_run1   fine-tuned dns64, run 1 (lr 1e-4, diverged) epoch-10 best.pt } all run level-tied
  demucs_asr       P1a: dns64 fine-tuned with L_ASR + lambda * L_STFT, best_wer.pt     }

Resumable: existing outputs are kept unless --force.

  python scripts/baselines.py --method wiener --splits test_seen test_unseen
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.enhance import align_channels, delay_and_sum, peak_guard, wiener_filter  # noqa: E402

METHODS = ["raw", "wiener", "demucs_zeroshot", "demucs_ft_wer", "demucs_ft_loss", "demucs_ft_run1", "demucs_asr",
           "demucs_film_noise", "demucs_film_noise_mismatch",
           "raw_h1", "raw_h2", "raw_h3", "delay_and_sum", "demucs_m4",
           "demucs_m4_aligned"]
RAW_H = {"raw_h1": 1, "raw_h2": 2, "raw_h3": 3}                # hydrophone k unchanged (raw = h0)
M4 = ("demucs_m4", "demucs_m4_aligned")                       # P3a: all 4 hydrophones in
ALIGNED = ("demucs_m4_aligned",)                               # channels aligned onto h0 first (align_channels)
FILM = ("demucs_film_noise", "demucs_film_noise_mismatch")     # P1b: conditioned on a _gap
FINETUNED = ("demucs_ft_wer", "demucs_ft_loss", "demucs_ft_run1", "demucs_asr") + FILM + M4
_DEMUCS = {}


def _demucs(cfg, method):
    import torch
    from denoiser import pretrained

    if _DEMUCS.get("method") != method:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        if method in FILM:
            from src.film import film_model
            model = film_model(cfg)
        else:
            model = getattr(pretrained, cfg["baselines"]["demucs_model"])()
        if method in M4:
            from train_demucs import widen_first_conv
            model = widen_first_conv(model, 4)
        if method in FINETUNED:
            from train_demucs import LevelTied
            ck = Path(cfg["baselines"]["finetuned"][method])
            ck = ck if ck.is_absolute() else ROOT / ck
            state = torch.load(ck, map_location="cpu", weights_only=False)
            model.load_state_dict(state["model"])
            model = LevelTied(model)                 # output at the input's RMS, as in training
            print(f"loaded {ck} (epoch {state.get('epoch')}), level-tied", flush=True)
        model = model.to(dev).eval()
        if getattr(model, "inner", model).sample_rate != cfg["audio"]["fs"]:
            raise ValueError(f"demucs expects a different rate than {cfg['audio']['fs']} Hz")
        _DEMUCS.clear()
        _DEMUCS.update(model=model, dev=dev, method=method)
    return _DEMUCS


def enhance(method, x, gap, cfg):
    if method == "raw":
        return x
    if method == "wiener":
        return wiener_filter(x, gap, cfg["baselines"]["wiener"], cfg["audio"]["fs"])
    if method == "delay_and_sum":
        return delay_and_sum(x, cfg["audio"]["fs"], cfg["baselines"]["das"])
    if method == "demucs_zeroshot" or method in FINETUNED:
        import torch

        d = _demucs(cfg, method)
        if method in ALIGNED:
            x = align_channels(x, cfg["audio"]["fs"], cfg["baselines"]["align"])
        cond = [torch.from_numpy(gap).float()[None].to(d["dev"])] if method in FILM else []
        with torch.no_grad():
            inp = torch.from_numpy(np.ascontiguousarray(x.T if x.ndim == 2 else x[None])).float()[None]
            y = d["model"](inp.to(d["dev"]), *cond)[0, 0].cpu().numpy()
        if len(y) != len(x):
            raise ValueError(f"demucs output length {len(y)} != input length {len(x)}")
        return y.astype(np.float64)
    raise ValueError(f"unknown method {method!r}")


def _utt(m):
    return m.get("utt_id") or m["id"].rsplit("_snr", 1)[0]


def mismatch_donors(meta, seed):
    """{id: donor id}: for each example, a uniformly drawn example of a different utterance (P1b
    mismatched-probe control). Deterministic in (seed, set of ids)."""
    meta = sorted(meta, key=lambda m: m["id"])
    rng = np.random.default_rng(seed)
    out = {}
    for m in meta:
        cands = [c["id"] for c in meta if _utt(c) != _utt(m)]
        out[m["id"]] = cands[int(rng.integers(len(cands)))]
    return out


def run_method(method, split, cfg, data_root, outputs_root, force=False):
    """Write one output per example of split; returns the number written."""
    h = cfg["baselines"]["hydrophone"]
    src = Path(data_root) / split
    out = Path(outputs_root) / method / split
    out.mkdir(parents=True, exist_ok=True)
    with open(src / "metadata.csv", newline="") as f:
        meta = list(csv.DictReader(f))
    gap_of = {m["id"]: m["gap_path"] for m in meta} if "gap_path" in meta[0] else {}
    if method == "demucs_film_noise_mismatch":
        donors = mismatch_donors(meta, cfg["baselines"]["mismatch_seed"])
        with open(out / "donors.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "donor_id"])
            w.writerows(sorted(donors.items()))
        gap_of = {i: gap_of[j] for i, j in donors.items()}
    n = 0
    for k, m in enumerate(meta):
        path = out / f"{m['id']}.flac"
        if path.exists() and not force:
            continue
        rx = sf.read(src / m["rx_path"])[0]
        x = rx if method in M4 or method == "delay_and_sum" else rx[:, RAW_H.get(method, h)]
        gap = sf.read(src / gap_of[m["id"]])[0][:, h] if method == "wiener" or method in FILM else None
        y = x if method == "raw" or method in RAW_H else peak_guard(enhance(method, x, gap, cfg), cfg["audio"]["max_peak"])
        tmp = path.with_name(path.name + ".partial")
        sf.write(tmp, y, cfg["audio"]["fs"], subtype=cfg["audio"]["subtype"], format="FLAC")
        os.replace(tmp, path)
        n += 1
        if n % 100 == 0:
            print(f"  [{method} {split}] {k + 1}/{len(meta)}", flush=True)
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--splits", nargs="+", default=["test_seen", "test_unseen"])
    ap.add_argument("--config", default=ROOT / "configs" / "data.yaml")
    ap.add_argument("--data", default=None, help="dataset root (default: paths.processed)")
    ap.add_argument("--outputs", default=None, help="outputs root (default: evaluation.outputs)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    data = Path(a.data or ROOT / cfg["paths"]["processed"])
    outputs = Path(a.outputs or ROOT / cfg["evaluation"]["outputs"])
    for split in a.splits:
        n = run_method(a.method, split, cfg, data, outputs, a.force)
        print(f"{a.method} {split}: {n} outputs written to {outputs / a.method / split}", flush=True)


if __name__ == "__main__":
    main()
