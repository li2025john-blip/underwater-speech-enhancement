"""Step 10 QA checks. Run one check per subcommand; outputs go to results/ (no audio).

  python scripts/check_dataset.py ssb-band     # Step 5: shifted tx lies inside each channel's band
  python scripts/check_dataset.py loopback     # 10.1 SSB loopback WER (no channel)
  python scripts/check_dataset.py listen       # 10.2 noise-free replays -> data/qa/listen/
  python scripts/check_dataset.py snr          # 10.3 requested vs measured vs audio-band SNR
  python scripts/check_dataset.py align        # 10.4 lags, correlation peaks, residual offsets
  python scripts/check_dataset.py spectrogram  # 10.5 clean / received / aligned
  python scripts/check_dataset.py a4           # 10.6 raw Whisper WER + STOI/SI-SDR per family/SNR
  python scripts/check_dataset.py timing       # 10.7 seconds per example, projected full-set time
  python scripts/check_dataset.py all          # 10.1-10.7 in order

10.2-10.7 read the QA batch in data/qa/ (scripts/make_dataset.py --out data/qa).
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.channel import load_channel_table  # noqa: E402
from src.preprocess import assemble_tx, clean_target, ensure_chirp_file  # noqa: E402
from src.ssb import out_of_band_db, shift_up_for_channel  # noqa: E402

INK, INK2, SERIES1, BAND = "#0b0b0b", "#52514e", "#2a78d6", "#e8e7e3"


def channels_in_use(cfg, table):
    """One representative run per family in use (rows within a family share fc/band)."""
    fams = cfg["channels"]["train_families"] + cfg["channels"]["held_out_families"]
    out = {}
    for fam in fams:
        runs = cfg["channels"]["runs"][fam]
        for r in runs:
            out[r] = table[r]
    return out


def check_ssb_band(cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = load_channel_table(ROOT / cfg["channels"]["noise_table"])
    chans = channels_in_use(cfg, table)
    chirp = ensure_chirp_file(ROOT / cfg["chirp"]["file"], cfg)
    rows = list(csv.DictReader(open(ROOT / cfg["paths"]["manifests"] / "val.csv")))
    rows = rows[: cfg["qa"]["n_band_check"]]
    txs = [assemble_tx(clean_target(ROOT / r["path"], cfg), chirp, cfg)[0] for r in rows]

    fs_pb = cfg["ssb"]["fs_passband_hz"]
    results, example = [], {}
    for name, ch in chans.items():
        oobs = []
        for i, tx in enumerate(txs):
            x, f_shift = shift_up_for_channel(tx, cfg, ch)  # raises if out of band / Nyquist
            oobs.append(out_of_band_db(x, fs_pb, ch["band_lo_hz"], ch["band_hi_hz"]))
            if i == 0 and ch["family"] not in example:
                example[ch["family"]] = (name, ch, x, f_shift)
        results.append({"channel": name, "family": ch["family"], "fc_hz": ch["fc_hz"],
                        "f_shift_hz": f_shift, "band_lo_hz": ch["band_lo_hz"],
                        "band_hi_hz": ch["band_hi_hz"], "speech_lo_hz": f_shift + 300,
                        "speech_hi_hz": f_shift + 3400, "n_utts": len(txs),
                        "worst_out_of_band_db": max(oobs), "median_out_of_band_db": np.median(oobs)})

    out_dir = ROOT / cfg["paths"]["results"]
    with open(out_dir / "ssb_band_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        for r in results:
            w.writerow({k: (f"{v:.2f}" if isinstance(v, float) else v) for k, v in r.items()})
    for r in results:
        print(f"{r['channel']:10s} fc={r['fc_hz']:7.0f}  f_shift={r['f_shift_hz']:7.0f}  "
              f"speech {r['speech_lo_hz']:7.0f}-{r['speech_hi_hz']:7.0f} in band "
              f"{r['band_lo_hz']:7.0f}-{r['band_hi_hz']:7.0f}  out-of-band worst "
              f"{r['worst_out_of_band_db']:6.1f} dB, median {r['median_out_of_band_db']:6.1f} dB")

    # Figure: one panel per family, PSD of the first val utterance's shifted tx.
    fams = list(example)
    fig, axes = plt.subplots(len(fams), 1, figsize=(7, 1.9 * len(fams)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, fam in zip(axes, fams):
        name, ch, x, f_shift = example[fam]
        n = 1 << 16
        seg = x[: len(x) // n * n].reshape(-1, n) if len(x) >= n else x[None, :]
        p = np.mean(np.abs(np.fft.rfft(seg * np.hanning(seg.shape[1]), axis=1)) ** 2, axis=0)
        f = np.fft.rfftfreq(seg.shape[1], 1 / fs_pb) / 1e3
        db = 10 * np.log10(p / p.max() + 1e-30)
        ax.axvspan(ch["band_lo_hz"] / 1e3, min(ch["band_hi_hz"], fs_pb / 2) / 1e3, color=BAND, lw=0)
        ax.plot(f, db, color=SERIES1, lw=1)
        ax.set_ylim(-100, 5)
        ax.set_title(f"{fam} ({name}): fc {ch['fc_hz']/1e3:.2f} kHz, f_shift {f_shift/1e3:.2f} kHz; "
                     f"shaded = valid band", fontsize=9, color=INK, loc="left")
        ax.set_ylabel("PSD (dB)", fontsize=8, color=INK2)
        ax.tick_params(labelsize=8, colors=INK2)
        ax.grid(axis="y", color=BAND, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[-1].set_xlabel("Frequency (kHz)", fontsize=8, color=INK2)
    axes[-1].set_xlim(0, fs_pb / 2e3)
    fig.tight_layout()
    fig.savefig(out_dir / "ssb_band_check.png", dpi=150)
    print(f"wrote {out_dir / 'ssb_band_check.csv'} and {out_dir / 'ssb_band_check.png'}")


# --- shared helpers for 10.1-10.7 ---------------------------------------------------

FAMILY_COLOR = {"purple": "#6250d6", "yellow": "#eda100", "blue": "#2a78d6", "black": "#52514e",
                "pink": "#e87ba4"}
QA = ROOT / "data" / "qa"
SPLITS_QA = ["test_seen", "test_unseen", "val", "train"]
_WHISPER = {}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _style(ax):
    ax.tick_params(labelsize=8, colors=INK2)
    ax.grid(axis="y", color=BAND, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def read_meta(split):
    path = QA / split / "metadata.csv"
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"wrote {path}")


def transcribe(audios, cfg):
    """Whisper with the fixed CLAUDE.md settings; audios are 16 kHz mono float arrays."""
    import torch
    import whisper

    wc = cfg["whisper"]
    if "model" not in _WHISPER:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _WHISPER.update(model=whisper.load_model(wc["model"], device=dev), fp16=dev == "cuda")
    out = []
    for a in audios:
        r = _WHISPER["model"].transcribe(np.asarray(a, dtype=np.float32), temperature=wc["temperature"],
                                         language=wc["language"],
                                         condition_on_previous_text=wc["condition_on_previous_text"],
                                         fp16=_WHISPER["fp16"])
        out.append(r["text"])
    return out


def representative_runs(cfg):
    """First run of every family in use (runs within a family share fc and band)."""
    c = cfg["channels"]
    return {fam: c["runs"][fam][0] for fam in c["train_families"] + c["held_out_families"] if c["runs"][fam]}


def _regenerate(cfg, split, utt_id, snr):
    """Rebuild one QA example in memory (deterministic): returns clean, sim, mix, alignment."""
    from src.channel import mix_at_snr, simulate_channel
    from src.preprocess import align_and_crop

    row = next(r for r in csv.DictReader(open(ROOT / cfg["paths"]["manifests"] /
                                              ("test.csv" if split.startswith("test") else f"{split}.csv")))
               if r["id"] == utt_id)
    chirp = ensure_chirp_file(ROOT / cfg["chirp"]["file"], cfg)
    clean = clean_target(ROOT / row["path"], cfg)
    tx, s0 = assemble_tx(clean, chirp, cfg)
    sim = simulate_channel(tx, s0, len(clean), cfg, split, utt_id, ROOT)
    mix = mix_at_snr(sim, sim["meta"]["snr_random_db"] if snr is None else snr, cfg)
    return clean, sim, mix, align_and_crop(mix["r16"], chirp, len(clean), cfg), chirp


# --- 10.1 ------------------------------------------------------------------------------

def check_loopback(cfg):
    import soundfile as sf
    from src.metrics import corpus_wer
    from src.ssb import shift_down_to_audio

    rows = list(csv.DictReader(open(ROOT / cfg["paths"]["manifests"] / "val.csv")))[: cfg["qa"]["n_loopback"]]
    table = load_channel_table(ROOT / cfg["channels"]["noise_table"])
    runs = representative_runs(cfg)
    refs = [r["transcript"] for r in rows]
    orig = [sf.read(ROOT / r["path"])[0] for r in rows]
    bl = [clean_target(ROOT / r["path"], cfg) for r in rows]
    results = [{"condition": "original (full band)", "n": len(rows), "wer": corpus_wer(refs, transcribe(orig, cfg)),
                "median_ser_db": float("nan"), "min_ser_db": float("nan")},
               {"condition": "band-limited (clean target)", "n": len(rows),
                "wer": corpus_wer(refs, transcribe(bl, cfg)), "median_ser_db": float("nan"), "min_ser_db": float("nan")}]
    for fam, run in runs.items():
        loops, sers = [], []
        for c in bl:
            x_pb, fsh = shift_up_for_channel(c, cfg, table[run])
            y = shift_down_to_audio(x_pb[:, None], cfg, fsh)[:, 0]
            loops.append(y)
            sers.append(10 * np.log10(np.sum(c ** 2) / np.sum((y - c) ** 2)))
        results.append({"condition": f"loopback {fam} (f_shift {fsh:.0f} Hz)", "n": len(rows),
                        "wer": corpus_wer(refs, transcribe(loops, cfg)),
                        "median_ser_db": float(np.median(sers)), "min_ser_db": float(np.min(sers))})
    write_csv(ROOT / cfg["paths"]["results"] / "qa_loopback.csv", results)
    wer_bl = results[1]["wer"]
    for r in results:
        flag = "" if not r["condition"].startswith("loopback") else \
            ("  PASS" if abs(r["wer"] - wer_bl) <= 0.01 else "  FAIL (|dWER| > 1 point vs band-limited)")
        print(f"  {r['condition']:38s} WER {100 * r['wer']:5.2f}%  SER median {r['median_ser_db']:5.1f} dB{flag}")


# --- 10.2 ------------------------------------------------------------------------------

def check_listen(cfg):
    import soundfile as sf
    sys.path.insert(0, str(ROOT / "scripts"))
    from make_dataset import pcm16_gain
    from src.preprocess import align_and_crop

    out = QA / "listen"
    out.mkdir(parents=True, exist_ok=True)
    meta = read_meta("test_seen")
    picks, lines = {}, []
    for m in meta:
        picks.setdefault(m["family"], m)
    for fam, m in list(picks.items())[: cfg["qa"]["n_listen_examples"]]:
        clean, sim, _, _, chirp = _regenerate(cfg, "test_seen", m["utt_id"], float(m["snr_requested_db"]))
        al = align_and_crop(sim["y16"], chirp, len(clean), cfg)        # noise-free received
        g = pcm16_gain(al["rx"], cfg["audio"]["max_peak"])
        base = f"{m['utt_id']}_{fam}_{m['channel']}"
        sf.write(out / f"{base}_noisefree_rx.flac", g * al["rx"], cfg["audio"]["fs"], subtype=cfg["audio"]["subtype"])
        sf.write(out / f"{base}_clean.flac", clean, cfg["audio"]["fs"], subtype=cfg["audio"]["subtype"])
        lines.append(f"{base}: noise-free replay through {m['channel']} (start {m['start_s']} s), "
                     f"corr peak {al['corr_peak']:.3f}, residual {m['align_residual_samples']} samples; "
                     f"files data/qa/listen/{base}_noisefree_rx.flac (4 ch) and _clean.flac")
    (ROOT / cfg["paths"]["results"] / "qa_listen.txt").write_text(
        "10.2 noise-free replays for listening (audio is not committed; regenerate with "
        "`python scripts/check_dataset.py listen`)\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


# --- 10.3 ------------------------------------------------------------------------------

def check_snr(cfg):
    plt = _plt()
    meta = [m for sp in SPLITS_QA for m in read_meta(sp)]
    rows = []
    for sp in SPLITS_QA:
        for fam in FAMILY_COLOR:
            g = [m for m in meta if m["split"] == sp and m["family"] == fam]
            if not g:
                continue
            req = np.array([float(m["snr_requested_db"]) for m in g])
            meas = np.array([float(m["snr_measured_db"]) for m in g])
            aud = np.array([float(m["snr_audio_db"]) for m in g])
            rows.append({"split": sp, "family": fam, "n": len(g), "max_abs_measured_minus_requested_db":
                         float(np.max(np.abs(meas - req))), "mean_audio_minus_requested_db": float(np.mean(aud - req)),
                         "min_audio_minus_requested_db": float(np.min(aud - req)),
                         "max_audio_minus_requested_db": float(np.max(aud - req))})
    write_csv(ROOT / cfg["paths"]["results"] / "qa_snr.csv", rows)
    fig, ax = plt.subplots(figsize=(6, 4))
    lo, hi = cfg["snr"]["train_val_uniform_db"]
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
    for fam, col in FAMILY_COLOR.items():
        g = [m for m in meta if m["family"] == fam]
        if g:
            ax.scatter([float(m["snr_requested_db"]) for m in g], [float(m["snr_audio_db"]) for m in g],
                       s=14, color=col, label=f"{fam} (n={len(g)})", edgecolor="white", linewidth=0.5)
    ax.set_xlabel("requested in-band SNR (dB)", fontsize=8, color=INK2)
    ax.set_ylabel("audio-band SNR after shift-down (dB)", fontsize=8, color=INK2)
    ax.set_title("10.3 SNR: dashed = requested", fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=7, frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(ROOT / cfg["paths"]["results"] / "qa_snr.png", dpi=150)
    for r in rows:
        print(f"  {r['split']:11s} {r['family']:7s} n={r['n']:3d} |meas-req| max {r['max_abs_measured_minus_requested_db']:.3f} dB, "
              f"audio-req mean {r['mean_audio_minus_requested_db']:+.2f} [{r['min_audio_minus_requested_db']:+.2f}, "
              f"{r['max_audio_minus_requested_db']:+.2f}] dB")


# --- 10.4 ------------------------------------------------------------------------------

def check_align(cfg):
    plt = _plt()
    meta = [m for sp in SPLITS_QA for m in read_meta(sp)]
    fams = [f for f in FAMILY_COLOR if any(m["family"] == f for m in meta)]
    rows = []
    for fam in fams:
        g = [m for m in meta if m["family"] == fam]
        pk = np.array([float(m["corr_peak"]) for m in g])
        lag = np.array([int(m["align_lag"]) for m in g])
        res = np.abs(np.array([int(m["align_residual_samples"]) for m in g]))
        rows.append({"family": fam, "n": len(g), "fail_rate": float(np.mean([m["align_fail"] == "True" for m in g])),
                     "truncated_rate": float(np.mean([m["truncated"] == "True" for m in g])),
                     "corr_peak_min": float(pk.min()), "corr_peak_median": float(np.median(pk)),
                     "lag_median": float(np.median(lag)), "lag_max": int(lag.max()),
                     "residual_abs_median_samples": float(np.median(res)),
                     "residual_abs_p90_samples": float(np.percentile(res, 90)), "residual_abs_max_samples": int(res.max()),
                     "residual_abs_max_ms": float(res.max() / cfg["audio"]["fs"] * 1e3)})
    allm = meta
    rows.append({"family": "all", "n": len(allm), "fail_rate": float(np.mean([m["align_fail"] == "True" for m in allm])),
                 "truncated_rate": float(np.mean([m["truncated"] == "True" for m in allm])),
                 **{k: float("nan") for k in list(rows[0])[4:]}})
    write_csv(ROOT / cfg["paths"]["results"] / "qa_align.csv", rows)
    fig, axes = plt.subplots(len(fams), 3, figsize=(9, 1.8 * len(fams)), sharex="col")
    axes = np.atleast_2d(axes)
    thr = cfg["alignment"]["min_corr_peak"]
    for i, fam in enumerate(fams):
        g = [m for m in meta if m["family"] == fam]
        col = FAMILY_COLOR[fam]
        axes[i, 0].hist([int(m["align_lag"]) for m in g], bins=30, color=col)
        axes[i, 1].hist([float(m["corr_peak"]) for m in g], bins=np.linspace(0, 1, 41), color=col)
        axes[i, 1].axvline(thr, color=INK, lw=1, ls="--")
        axes[i, 2].hist([int(m["align_residual_samples"]) for m in g], bins=np.arange(-100, 101, 5), color=col)
        axes[i, 0].set_ylabel(f"{fam}\n(n={len(g)})", fontsize=8, color=INK)
        for ax in axes[i]:
            _style(ax)
    for ax, t in zip(axes[-1], ["alignment lag (samples @16 kHz)", f"correlation peak (dashed = threshold {thr})",
                                "residual offset (samples @16 kHz)"]):
        ax.set_xlabel(t, fontsize=8, color=INK2)
    axes[0, 0].set_title("10.4 alignment", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(ROOT / cfg["paths"]["results"] / "qa_align.png", dpi=150)
    for r in rows:
        print("  " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))


# --- 10.5 ------------------------------------------------------------------------------

def check_spectrogram(cfg):
    from scipy.signal import spectrogram
    plt = _plt()
    m = next(m for m in read_meta("test_seen") if float(m["snr_requested_db"]) == 10)
    clean, sim, mix, al, _ = _regenerate(cfg, "test_seen", m["utt_id"], 10)
    fs = cfg["audio"]["fs"]
    sigs = [("clean target", clean), (f"received, hydrophone 0, before alignment ({m['channel']}, 10 dB)",
                                      mix["r16"][:, 0]), ("received, aligned crop", al["rx"][:, 0])]
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=False)
    for ax, (title, x) in zip(axes, sigs):
        f, t, S = spectrogram(x, fs, nperseg=512, noverlap=384)
        ax.pcolormesh(t, f / 1e3, 10 * np.log10(S + 1e-14), shading="auto", cmap="Greys", vmin=-130, vmax=-50)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_ylabel("kHz", fontsize=8, color=INK2)
        ax.set_ylim(0, 4.2)
        ax.tick_params(labelsize=8, colors=INK2)
    axes[-1].set_xlabel("time (s)", fontsize=8, color=INK2)
    fig.suptitle(f"10.5 {m['utt_id']}: chirp at 0-0.5 s and gap in the received panel", fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(ROOT / cfg["paths"]["results"] / "qa_spectrogram.png", dpi=150)
    print(f"wrote {ROOT / cfg['paths']['results'] / 'qa_spectrogram.png'} ({m['id']})")


# --- 10.6 ------------------------------------------------------------------------------

def check_a4(cfg):
    import soundfile as sf
    from pystoi import stoi
    from src.metrics import corpus_wer, si_sdr
    plt = _plt()

    fs = cfg["audio"]["fs"]
    meta = read_meta("test_seen") + read_meta("test_unseen")
    rx0, cleans = [], {}
    for m in meta:
        d = QA / m["split"]
        rx0.append(sf.read(d / m["rx_path"])[0][:, 0])
        cleans.setdefault((m["split"], m["clean_path"]), sf.read(d / m["clean_path"])[0])
    hyps = transcribe(rx0, cfg)
    per = []
    for m, x, h in zip(meta, rx0, hyps):
        c = cleans[(m["split"], m["clean_path"])]
        per.append({"id": m["id"], "split": m["split"], "family": m["family"], "channel": m["channel"],
                    "snr_db": int(float(m["snr_requested_db"])), "stoi": float(stoi(c, x, fs, extended=False)),
                    "si_sdr_db": si_sdr(c, x), "residual_samples": int(m["align_residual_samples"]),
                    "corr_peak": float(m["corr_peak"]), "ref": m["transcript"], "hyp": h.strip()})
    write_csv(ROOT / cfg["paths"]["results"] / "qa_a4_examples.csv", per)

    # Reference: Whisper on the clean (band-limited) targets of the same utterances.
    utts = {}
    for m in meta:
        utts.setdefault(m["utt_id"], (m["split"], m["clean_path"], m["transcript"]))
    u = list(utts.values())
    wer_clean = corpus_wer([t for _, _, t in u], transcribe([cleans[(sp, cp)] for sp, cp, _ in u], cfg))

    agg = [{"split": "clean target", "family": "-", "snr_db": "-", "n": len(u), "wer": wer_clean,
            "stoi_mean": float("nan"), "si_sdr_mean_db": float("nan"), "residual_abs_mean_samples": float("nan")}]
    keys = sorted({(p["split"], p["family"], p["snr_db"]) for p in per}) + \
        sorted({(p["split"], "all", p["snr_db"]) for p in per})
    for sp, fam, snr in keys:
        g = [p for p in per if p["split"] == sp and p["snr_db"] == snr and (fam == "all" or p["family"] == fam)]
        agg.append({"split": sp, "family": fam, "snr_db": snr, "n": len(g),
                    "wer": corpus_wer([p["ref"] for p in g], [p["hyp"] for p in g]),
                    "stoi_mean": float(np.mean([p["stoi"] for p in g])),
                    "si_sdr_mean_db": float(np.mean([p["si_sdr_db"] for p in g])),
                    "residual_abs_mean_samples": float(np.mean([abs(p["residual_samples"]) for p in g]))})
    write_csv(ROOT / cfg["paths"]["results"] / "qa_a4_wer.csv", agg)

    grid = cfg["snr"]["test_grid_db"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
    for fam, col in FAMILY_COLOR.items():
        g = [a for a in agg if a["family"] == fam]
        if not g:
            continue
        xs = [a["snr_db"] for a in g]
        n = g[0]["n"]
        for ax, key, scale in ((axes[0], "wer", 100), (axes[1], "stoi_mean", 1)):
            ax.plot(xs, [scale * a[key] for a in g], color=col, lw=2, marker="o", ms=5,
                    label=f"{fam} ({g[0]['split']}, n={n}/SNR)")
    axes[0].axhline(100 * wer_clean, color=INK2, lw=1, ls="--")
    axes[0].text(grid[0], 100 * wer_clean + 3, f"clean target {100 * wer_clean:.1f}%", fontsize=7, color=INK2, ha="left")
    axes[0].set_ylabel("raw WER, hydrophone 0 (%)", fontsize=8, color=INK2)
    axes[1].set_ylabel("STOI (raw vs clean)", fontsize=8, color=INK2)
    for ax in axes:
        ax.set_xlabel("requested in-band SNR (dB)", fontsize=8, color=INK2)
        ax.set_xticks(grid)
        _style(ax)
    axes[0].legend(fontsize=7, frameon=False)
    axes[0].set_title("10.6 A4: raw Whisper (small.en) per family", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(ROOT / cfg["paths"]["results"] / "qa_a4_wer.png", dpi=150)
    for a in agg:
        print(f"  {a['split']:12s} {a['family']:7s} snr {str(a['snr_db']):>3s} n={a['n']:3d} WER {100 * a['wer']:6.1f}%  "
              f"STOI {a['stoi_mean']:.3f}  SI-SDR {a['si_sdr_mean_db']:6.1f} dB  |resid| {a['residual_abs_mean_samples']:.1f}")


# --- 10.7 ------------------------------------------------------------------------------

def check_timing(cfg, workers_list=(1, 6, 8), n_utts=12):
    import tempfile
    import time
    sys.path.insert(0, str(ROOT / "scripts"))
    from make_dataset import run_split

    man = {s: list(csv.DictReader(open(ROOT / cfg["paths"]["manifests"] / f"{s}.csv"))) for s in ("train", "val", "test")}
    bench = man["val"][:n_utts]
    bench_s = sum(float(r["duration"]) for r in bench)
    # Full set: one channel simulation per utterance (test utterances are simulated once per split).
    full_s = 2 * sum(float(r["duration"]) for r in man["test"]) + sum(float(r["duration"]) for r in man["val"]) + \
        sum(float(r["duration"]) for r in man["train"])
    n_utt_full = 2 * len(man["test"]) + len(man["val"]) + len(man["train"])
    rows = []
    for w in workers_list:
        with tempfile.TemporaryDirectory(dir=QA) as tmp:
            t0 = time.time()
            run_split("val", cfg, ROOT, Path(tmp), limit=n_utts, workers=w)
            wall = time.time() - t0
        rows.append({"workers": w, "bench_utterances": n_utts, "bench_speech_s": bench_s, "wall_s": wall,
                     "wall_s_per_utterance": wall / n_utts, "wall_s_per_speech_s": wall / bench_s,
                     "projected_full_set_h": wall / bench_s * full_s / 3600,
                     "full_set_utterances": n_utt_full, "full_set_examples": 2 * 4 * len(man["test"]) +
                     len(man["val"]) + len(man["train"])})
        print(f"  workers {w}: {wall:.1f} s for {n_utts} utterances ({bench_s:.0f} s speech) -> "
              f"projected {rows[-1]['projected_full_set_h']:.2f} h for the full set", flush=True)
    for sp in SPLITS_QA:
        el = [float(m["elapsed_s"]) for m in read_meta(sp)]
        if el:
            print(f"  QA batch {sp}: mean per-example worker time {np.mean(el):.1f} s (n={len(el)}, 6 workers)")
    write_csv(ROOT / cfg["paths"]["results"] / "qa_timing.csv", rows)


CHECKS = {"ssb-band": check_ssb_band, "loopback": check_loopback, "listen": check_listen, "snr": check_snr,
          "align": check_align, "spectrogram": check_spectrogram, "a4": check_a4, "timing": check_timing}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("check", choices=list(CHECKS) + ["all"])
    ap.add_argument("--config", default=ROOT / "configs/data.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    names = ["loopback", "listen", "snr", "align", "spectrogram", "a4", "timing"] if args.check == "all" \
        else [args.check]
    for name in names:
        print(f"== {name}", flush=True)
        CHECKS[name](cfg)


if __name__ == "__main__":
    main()
