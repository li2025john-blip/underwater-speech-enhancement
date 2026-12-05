"""Shared evaluation: every method is scored only through this script (CLAUDE.md Block 1).

Input:  {outputs}/{method}/{split}/{id}.flac  (1 channel, 16 kHz, same length as the clean target,
        one file per example id in {data}/{split}/metadata.csv)
Scores: corpus WER (frozen Whisper, fixed settings, EnglishTextNormalizer, jiwer), STOI and
        phase-compensated segmental SI-SDR (si_sdr_pc) against the clean target.
Groups: split x family x SNR, plus split x SNR with family = all. 95% percentile bootstrap CIs over
        utterances (resamples keyed by the group, so methods are paired by construction).
Caches: transcripts.csv (hypotheses) and signal_metrics.csv next to the outputs, keyed by id and the
        output file's SHA-1; --force recomputes.
Writes: results.csv rows for (method, split) are replaced; wer_vs_snr.png is redrawn from all rows.

  python scripts/evaluate.py --method raw --splits test_seen test_unseen
  python scripts/evaluate.py --compare raw wiener --splits test_seen test_unseen
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import bootstrap_ci, bootstrap_indices, paired_diff_ci, si_sdr_pc, word_error_counts  # noqa: E402

RESULT_FIELDS = ["method", "split", "family", "snr_db", "n_utts", "n_words", "wer", "wer_ci_lo",
                 "wer_ci_hi", "stoi", "si_sdr_pc", "sub_rate", "del_rate", "ins_rate"]
# sub/del/ins rates: corpus totals / reference words; they sum to wer.
COMPARE_FIELDS = ["method_a", "method_b", "split", "family", "snr_db", "n_utts", "n_words", "wer_a",
                  "wer_b", "wer_diff", "diff_ci_lo", "diff_ci_hi"]
CHUNK = 25          # transcribe / score this many examples between cache writes


# --- per-example scoring ---------------------------------------------------------------------

def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    tmp = Path(str(path) + ".partial")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def _snr_key(split, m):
    return int(round(float(m["snr_requested_db"]))) if split.startswith("test") else "all"


def _load_cache(path):
    return {r["id"]: r for r in read_csv(path)} if path.exists() else {}


def _cached(cache, todo_ids, compute, path, fields, sha):
    """Fill cache rows for todo_ids via compute(ids) -> list of dicts, saving every CHUNK.

    Each unique audio file (SHA-1) is computed once: ids whose file matches an already cached or
    just computed one reuse that row (e.g. channel_only repeats one file across the SNR grid).
    """
    known = {}
    for r in cache.values():
        known.setdefault(r["audio_sha1"], r)
    reps, seen = [], set()
    for i in todo_ids:                       # one representative id per not-yet-known file
        if sha[i] not in known and sha[i] not in seen:
            seen.add(sha[i])
            reps.append(i)
    for i in range(0, len(reps), CHUNK):
        ids = reps[i:i + CHUNK]
        for j, vals in zip(ids, compute(ids)):
            known[sha[j]] = {"id": j, "audio_sha1": sha[j], **vals}
        for j in todo_ids:
            if sha[j] in known:
                cache[j] = {**known[sha[j]], "id": j}
        write_csv(path, [cache[k] for k in sorted(cache)], fields)
        print(f"  {path.name}: {min(i + CHUNK, len(reps))}/{len(reps)} unique", flush=True)
    for j in todo_ids:
        cache[j] = {**known[sha[j]], "id": j}
    if todo_ids:
        write_csv(path, [cache[k] for k in sorted(cache)], fields)


def register_run(outputs_root, name, audio_from, recognizer, checkpoint=None):
    """Named run: score outputs/<audio_from> audio with `recognizer`, caching under outputs/<name>.
    Written once; re-registering the name with different values raises."""
    run = {"audio_from": audio_from, "recognizer": recognizer, "checkpoint": checkpoint}
    path = Path(outputs_root) / name / "run.json"
    old = read_run(outputs_root, name)
    if old is not None and old != run:
        raise ValueError(f"{path} already defines {old}, not {run}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run, indent=1) + "\n")
    return run


def read_run(outputs_root, name):
    path = Path(outputs_root) / name / "run.json"
    return json.loads(path.read_text()) if path.exists() else None


def score_examples(method, split, cfg, data_root, outputs_root, asr, force=False):
    """Per-example dicts: id, family, snr_db, errors, words, stoi, si_sdr_pc.

    asr(list of (id, audio)) -> list of hypothesis strings. A named run (run.json) reads its audio
    from outputs/<audio_from> and keeps its caches under outputs/<method>.
    """
    from pystoi import stoi

    ev, fs = cfg["evaluation"], cfg["audio"]["fs"]
    meta = read_csv(Path(data_root) / split / "metadata.csv")
    run = read_run(outputs_root, method)
    cache_dir = Path(outputs_root) / method / split
    # array recognizer: all hydrophones of {id}_rx.flac ("rx"), or hydrophone 0 copied to every channel ("rx_h0copy",
    # the control separating the extra hydrophones from the front end's added parameters)
    # "rx_das*": the 4 hydrophones plus outputs/delay_and_sum/{id}.flac as a 5th channel (whisper_lora_array_das_2k,
    # dasanchor); _dascopy: x[:, 4] = x[:, 0]; _h0copy: h0 into all 5; _das123: x[:, 1:4] = x[:, 4]
    # "rx_das_m4a*" (experimental fusion models, appendix only): + outputs/demucs_m4_aligned/{id}.flac as channel 6 (whisper_lora_fusion_2k); _demucs2das: x[:, 5] = x[:, 4]
    mode = run["audio_from"] if run else None
    multi = mode in RX_MODES
    appended = (["delay_and_sum"] if multi and mode.startswith("rx_das") else []) + \
               (["demucs_m4_aligned"] if multi and mode.startswith("rx_das_m4a") else [])
    by_id = {m["id"]: m for m in meta}
    if multi and mode.startswith("rx_aligned"):   # per-utterance aligned 4 channels (scripts/align_rx.py)
        ar = Path(cfg["evaluation"]["aligned_root"])
        out = (ar if ar.is_absolute() else ROOT / ar) / split
        path_of = {i: out / f"{i}.flac" for i in by_id}
        extra_of = {}
    elif multi:
        out = Path(data_root) / split
        path_of = {i: out / m["rx_path"] for i, m in by_id.items()}
        extra_of = {src: {i: Path(outputs_root) / src / split / f"{i}.flac" for i in by_id} for src in appended}
        for src, paths in extra_of.items():
            missing = [i for i, p in paths.items() if not p.exists()]
            if missing:
                raise FileNotFoundError(f"{len(missing)} {src} outputs missing (e.g. {paths[missing[0]]})")
    else:
        out = Path(outputs_root) / (run["audio_from"] if run else method) / split
        path_of = {i: out / f"{i}.flac" for i in by_id}
    missing = [i for i, p in path_of.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(meta)} outputs missing in {out} "
                                f"(e.g. {path_of[missing[0]].name})")
    sha = {i: hashlib.sha1(p.read_bytes() + b"".join(extra_of[src][i].read_bytes() for src in appended)).hexdigest()
           for i, p in path_of.items()}
    clean_cache = {}

    def audio(i, all_channels=False):
        """(x, clean). x is mono; for an rx named run, (T, M) if all_channels else hydrophone 0."""
        x, f = sf.read(path_of[i], dtype="int16" if multi else "float64")
        if multi:
            x = x.astype(np.float32) / 32768.0           # as the array recognizer was trained and validated
            for src in appended:
                d = sf.read(extra_of[src][i], dtype="int16")[0].astype(np.float32) / 32768.0
                if len(d) != len(x):
                    raise ValueError(f"{extra_of[src][i]}: length {len(d)} != rx length {len(x)}")
                x = np.column_stack([x, d])
            if mode.endswith("h0copy"):
                x = np.repeat(x[:, :1], x.shape[1], axis=1)
            elif mode == "rx_das_dascopy":
                x[:, 4] = x[:, 0]
            elif mode in ("rx_das_das123", "rx_das_m4a_das123"):
                x[:, 1:4] = x[:, 4:5]
            elif mode == "rx_das_m4a_demucs2das":
                x[:, 5] = x[:, 4]
            x = x if all_channels else x[:, 0].astype(np.float64)
        elif x.ndim == 2 and x.shape[1] == 1:
            x = x[:, 0]
        if f != fs or (x.ndim != 1 and not all_channels):
            raise ValueError(f"{path_of[i]}: need 1 channel at {fs} Hz, got shape {x.shape} at {f} Hz")
        cp = Path(data_root) / split / by_id[i]["clean_path"]
        if cp not in clean_cache:
            clean_cache.clear()
            clean_cache[cp] = sf.read(cp)[0]
        c = clean_cache[cp]
        if len(x) != len(c):
            raise ValueError(f"{path_of[i]}: length {len(x)} != clean target length {len(c)}")
        return x, c

    for i in by_id:          # validate every file before spending GPU time
        audio(i)

    cache_dir.mkdir(parents=True, exist_ok=True)
    tpath, spath = cache_dir / "transcripts.csv", cache_dir / "signal_metrics.csv"
    tcache = {} if force else _load_cache(tpath)
    scache = {} if force else _load_cache(spath)
    if run and not multi and not force:       # same audio -> same signal metrics: seed from its folder
        for i, r in _load_cache(out / "signal_metrics.csv").items():
            if i not in scache or scache[i]["audio_sha1"] != sha.get(i):
                scache[i] = r
    stale = lambda cache: [i for i in by_id if i not in cache or cache[i]["audio_sha1"] != sha[i]]

    _cached(tcache, stale(tcache), lambda ids: [{"hypothesis": h} for h in asr([(i, audio(i, all_channels=multi)[0]) for i in ids])],
            tpath, ["id", "audio_sha1", "hypothesis"], sha)

    def signal(ids):
        res = []
        for i in ids:
            x, c = audio(i)
            res.append({"stoi": f"{stoi(c, x, fs, extended=ev['stoi_extended']):.6f}",
                        "si_sdr_pc": f"{si_sdr_pc(c, x, fs, ev['si_sdr_pc_segment_s']):.4f}"})
        return res
    _cached(scache, stale(scache), signal, spath, ["id", "audio_sha1", "stoi", "si_sdr_pc"], sha)

    per = []
    for i, m in by_id.items():
        c = word_error_counts(m["transcript"], tcache[i]["hypothesis"])
        per.append({"id": i, "family": m["family"], "snr_db": _snr_key(split, m),
                    "errors": c["sub"] + c["del"] + c["ins"], "words": c["words"], "sub": c["sub"],
                    "del": c["del"], "ins": c["ins"], "stoi": float(scache[i]["stoi"]),
                    "si_sdr_pc": float(scache[i]["si_sdr_pc"])})
    return per


# --- grouping, bootstrap, comparison ---------------------------------------------------------

def _groups(per):
    """{(family, snr): [examples sorted by id]} with family = all added for each SNR."""
    g = defaultdict(list)
    for p in per:
        g[(p["family"], p["snr_db"])].append(p)
        g[("all", p["snr_db"])].append(p)
    order = lambda k: (k[0] == "all", k[0], (1, 0) if k[1] == "all" else (0, k[1]))
    return {k: sorted(g[k], key=lambda p: p["id"]) for k in sorted(g, key=order)}


def _idx(cfg, split, key, n):
    return bootstrap_indices(cfg["seed"], (split, *key), n, cfg["evaluation"]["n_bootstrap"])


def group_results(method, split, per, cfg):
    rows = []
    for key, ex in _groups(per).items():
        e = np.array([p["errors"] for p in ex])
        w = np.array([p["words"] for p in ex])
        lo, hi = bootstrap_ci(e, w, _idx(cfg, split, key, len(ex)), cfg["evaluation"]["ci"])
        rows.append(dict(zip(RESULT_FIELDS, [
            method, split, key[0], key[1], len(ex), int(w.sum()), round(e.sum() / w.sum(), 6),
            round(lo, 6), round(hi, 6), round(float(np.mean([p["stoi"] for p in ex])), 4),
            round(float(np.mean([p["si_sdr_pc"] for p in ex])), 3),
            *(round(sum(p[k] for p in ex) / w.sum(), 6) for k in ("sub", "del", "ins"))])))
    return rows


def compare_methods(method_a, per_a, method_b, per_b, split, cfg):
    """Paired bootstrap of WER(B) - WER(A) per group (same utterance resamples for both)."""
    if {p["id"] for p in per_a} != {p["id"] for p in per_b}:
        raise ValueError(f"{method_a} and {method_b} were scored on different examples of {split}")
    ga, gb = _groups(per_a), _groups(per_b)
    rows = []
    for key, ex_a in ga.items():
        ex_b = gb[key]
        ea, eb = np.array([p["errors"] for p in ex_a]), np.array([p["errors"] for p in ex_b])
        w = np.array([p["words"] for p in ex_a])
        lo, hi = paired_diff_ci(ea, eb, w, _idx(cfg, split, key, len(ex_a)), cfg["evaluation"]["ci"])
        wa, wb = ea.sum() / w.sum(), eb.sum() / w.sum()
        rows.append(dict(zip(COMPARE_FIELDS, [method_a, method_b, split, key[0], key[1], len(ex_a),
                                              int(w.sum()), round(wa, 6), round(wb, 6),
                                              round(wb - wa, 6), round(lo, 6), round(hi, 6)])))
    return rows


def update_results(path, rows):
    """Replace the rows of every (method, split) in rows; keep all other rows."""
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + ".lock"), "w") as lock:   # several scoring jobs may run at once
        fcntl.flock(lock, fcntl.LOCK_EX)
        replaced = {(r["method"], r["split"]) for r in rows}
        old = [r for r in read_csv(path) if (r["method"], r["split"]) not in replaced] if path.exists() else []
        allrows = old + [{k: r[k] for k in RESULT_FIELDS} for r in rows]
        snr = lambda v: (1, 0) if str(v) == "all" else (0, float(v))
        allrows.sort(key=lambda r: (r["method"], r["split"], r["family"] == "all", r["family"], snr(r["snr_db"])))
        write_csv(path, allrows, RESULT_FIELDS)


# --- figure ----------------------------------------------------------------------------------

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e8e7e3"
SPARE_COLORS = ["#e87ba4", "#008300", "#6250d6", "#e34948"]   # palette slots 5-8, in order
# reference conditions (not methods): neutral ink, dashed / dotted, drawn under the methods
REFERENCES = {"channel_only": (INK2, (0, (5, 3))), "clean_target": (INK2, (0, (1, 2)))}


def plot_wer_vs_snr(results_path, fig_path, method_colors=None):
    """WER vs SNR, families combined: one line per method with its 95% CI band; one panel per test
    split. Colour is fixed per method (config), never by rank; lines are direct-labelled."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in read_csv(results_path) if r["family"] == "all" and r["split"].startswith("test")]
    colors = dict(method_colors or {})
    refs = [m for m in REFERENCES if any(r["method"] == m for r in rows)]
    methods = [m for m in colors if any(r["method"] == m for r in rows)]
    methods += sorted({r["method"] for r in rows} - set(methods) - set(refs))
    spare = iter(SPARE_COLORS)
    for m in methods:
        colors.setdefault(m, next(spare, INK2))
    styles = {m: "-" for m in methods} | {m: REFERENCES[m][1] for m in refs}
    colors.update({m: REFERENCES[m][0] for m in refs})
    methods = refs + methods
    splits = ["test_seen", "test_unseen"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, constrained_layout=True)
    ymax = max([float(r["wer_ci_hi"]) for r in rows] + [0.1]) * 100
    for ax, split in zip(axes, splits):
        ends = []
        for m in methods:
            rs = sorted((r for r in rows if r["split"] == split and r["method"] == m), key=lambda r: float(r["snr_db"]))
            if not rs:
                continue
            x = [float(r["snr_db"]) for r in rs]
            y = [100 * float(r["wer"]) for r in rs]
            ref = m in REFERENCES
            ax.fill_between(x, [100 * float(r["wer_ci_lo"]) for r in rs], [100 * float(r["wer_ci_hi"]) for r in rs],
                            color=colors[m], alpha=0.08 if ref else 0.15, lw=0)
            ax.plot(x, y, color=colors[m], lw=1.5 if ref else 2, ls=styles[m], marker=None if ref else "o",
                    ms=5, mec="white", mew=1.5, label=m.replace("_", " ") if ref else m, zorder=1 if ref else 2)
            if ref:      # flat, nearly coincident lines near the axis: label only the upper one directly
                if m == "channel_only":   # (clean target is identified by the legend)
                    ax.annotate("channel only (clean target just below)", (x[0], y[0]), xytext=(2, 4),
                                textcoords="offset points", fontsize=7, color=INK2, va="bottom")
            else:
                ends.append([y[-1], m, x[-1]])
        # direct labels at the line ends, nudged apart where the lines converge (high SNR)
        ends.sort()
        gap = 0.045 * ymax
        for k in range(1, len(ends)):
            ends[k][0] = max(ends[k][0], ends[k - 1][0] + gap)
        for ly, m, lx in ends:
            ax.annotate(m, (lx, ly), xytext=(8, 0), textcoords="offset points", va="center",
                        fontsize=7.5, color=INK2)
        snrs = sorted({float(r["snr_db"]) for r in rows if r["split"] == split})
        ax.set_xticks(snrs)
        ax.set_xlim(min(snrs, default=0) - 1, max(snrs, default=20) + 6)
        ax.set_ylim(0, ymax * 1.05)
        ax.set_title(split.replace("_", " ") + (" (training families)" if split == "test_seen" else " (held-out)"),
                     fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel("SNR (dB, in-band)", fontsize=8.5, color=INK2)
        ax.tick_params(labelsize=8, colors=INK2, labelleft=True)
        ax.grid(axis="y", color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("WER (%), Whisper small.en", fontsize=8.5, color=INK2)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside lower center", ncol=min(len(labels), 5), fontsize=8, frameon=False)
    fig.suptitle("Word error rate vs SNR, families combined (bands: 95% bootstrap CI)", fontsize=10,
                 color=INK, x=0.01, ha="left")
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)


# --- CLI -------------------------------------------------------------------------------------

def whisper_asr(cfg):
    from src.asr import transcribe
    return lambda items: transcribe([a for _, a in items], cfg)


_RECOGNIZERS = {}


def recognizer_checkpoint(recognizers, name):
    """Checkpoint path of a recognizer name: None for plain 'whisper'; '<key>_feoff' -> <key>'s checkpoint."""
    if name == "whisper":
        return None
    for suffix in VARIANT_SUFFIXES:
        if name not in recognizers and name.endswith(suffix):
            return recognizers[name[:-len(suffix)]]
    return recognizers[name]
VARIANT_SUFFIXES = ("_feoff", "_winit")   # front end dropped / CBF weights reset to 1/C (same checkpoint)
RX_MODES = ("rx_aligned", "rx_aligned_h0copy", "rx", "rx_h0copy", "rx_das", "rx_das_dascopy", "rx_das_h0copy", "rx_das_das123",
            "rx_das_m4a", "rx_das_m4a_demucs2das", "rx_das_m4a_das123")


def recognizer_asr(cfg, name):
    """'whisper' = plain small.en; otherwise a key of evaluation.recognizers (a LoRA best_wer.pt) loaded
    into a fresh small.en. Loaded lazily, on the first stale transcript."""
    if name == "whisper":
        return whisper_asr(cfg)

    def asr(items):
        if name not in _RECOGNIZERS:
            import torch
            import whisper
            from src.lora import load_adapter
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            # "<key>_feoff": the same checkpoint with its array front end dropped (trained adapter on mono audio)
            feoff = name.endswith("_feoff") and name not in cfg["evaluation"]["recognizers"]
            ck = Path(recognizer_checkpoint(cfg["evaluation"]["recognizers"], name))
            model = whisper.load_model(cfg["whisper"]["model"], device=dev)
            info = load_adapter(model, ck if ck.is_absolute() else ROOT / ck, device=dev, allow_frontend=True)
            fe = None
            if "frontend" in info and not feoff:          # array recognizer (whisper_lora_array_2k): (M, T) input, own log-mel
                from src.array_frontend import load_frontend
                fe = load_frontend(info["frontend"], dev)
            winit = name.endswith("_winit") and name not in cfg["evaluation"]["recognizers"]
            if winit:                  # whisper_lora_cbf_2k control: beamformer weights back to 1/C, same adapter
                fe.reset_weights()
            print(f"recognizer {name}: {ck} (winit {winit}; step {info.get('step')}, front end {'yes' if fe else 'no'})", flush=True)
            _RECOGNIZERS[name] = (model, fe)
        from src.asr import transcribe
        model, fe = _RECOGNIZERS[name]
        if fe is None:
            return transcribe([a for _, a in items], cfg, model=model)
        from src.array_frontend import array_transcribe_mel
        with array_transcribe_mel(fe):
            return transcribe([np.ascontiguousarray(a.T) for _, a in items], cfg, model=model)
    return asr


def _run_asr(cfg, outputs, name):
    run = read_run(outputs, name)
    return recognizer_asr(cfg, run["recognizer"] if run else "whisper")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--method", help="method folder under --outputs to score")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="paired bootstrap of WER(B) - WER(A)")
    ap.add_argument("--splits", nargs="+", default=["test_seen", "test_unseen"])
    ap.add_argument("--config", default=ROOT / "configs" / "data.yaml")
    ap.add_argument("--data", default=None, help="dataset root (default: paths.processed)")
    ap.add_argument("--outputs", default=None, help="method outputs root (default: evaluation.outputs)")
    ap.add_argument("--results", default=None, help="results CSV (default: evaluation.results_csv)")
    ap.add_argument("--figure", default=None, help="WER-vs-SNR figure (default: evaluation.figure)")
    ap.add_argument("--force", action="store_true", help="recompute cached transcripts and signal metrics")
    ap.add_argument("--audio-from", default=None, help="named run: audio from this method folder (with --method)")
    ap.add_argument("--recognizer", default=None,
                    help="named run: 'whisper' or a key of evaluation.recognizers (LoRA checkpoint)")
    a = ap.parse_args()
    if bool(a.method) == bool(a.compare):
        ap.error("give exactly one of --method or --compare")
    cfg = yaml.safe_load(open(a.config))
    ev = cfg["evaluation"]
    data = Path(a.data or ROOT / cfg["paths"]["processed"])
    outputs = Path(a.outputs or ROOT / ev["outputs"])
    results = Path(a.results or ROOT / ev["results_csv"])
    figure = Path(a.figure or ROOT / ev["figure"])
    if a.method and (a.audio_from or a.recognizer):
        rec = a.recognizer or "whisper"
        register_run(outputs, a.method, a.audio_from or a.method, rec,
                     recognizer_checkpoint(ev["recognizers"], rec))

    if a.method:
        asr = _run_asr(cfg, outputs, a.method)
        rows = []
        for split in a.splits:
            print(f"[{a.method} {split}]", flush=True)
            rows += group_results(a.method, split, score_examples(a.method, split, cfg, data, outputs, asr, a.force), cfg)
        update_results(results, rows)
        plot_wer_vs_snr(results, figure, ev.get("method_colors"))
        for r in rows:
            if r["family"] == "all":
                print(f"{r['split']:12s} snr {r['snr_db']!s:>4}  WER {100 * r['wer']:5.1f}% "
                      f"[{100 * r['wer_ci_lo']:5.1f}, {100 * r['wer_ci_hi']:5.1f}]  STOI {r['stoi']:.3f}  "
                      f"si_sdr_pc {r['si_sdr_pc']:6.2f} dB  (n={r['n_utts']})")
        print(f"wrote {results} and {figure}")
    else:
        A, B = a.compare
        asr_a, asr_b = _run_asr(cfg, outputs, A), _run_asr(cfg, outputs, B)
        rows = []
        for split in a.splits:
            pa = score_examples(A, split, cfg, data, outputs, asr_a, a.force)
            pb = score_examples(B, split, cfg, data, outputs, asr_b, a.force)
            rows += compare_methods(A, pa, B, pb, split, cfg)
        path = results.parent / f"compare_{A}_vs_{B}.csv"
        write_csv(path, rows, COMPARE_FIELDS)
        for r in rows:
            if r["family"] == "all":
                print(f"{r['split']:12s} snr {r['snr_db']!s:>4}  WER {B} - {A} = {100 * r['wer_diff']:+5.1f} pts "
                      f"[{100 * r['diff_ci_lo']:+5.1f}, {100 * r['diff_ci_hi']:+5.1f}]")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
