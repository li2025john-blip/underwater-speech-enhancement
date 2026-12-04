"""Block 1 evaluation script: per-example scoring, caching, grouping, bootstrap, results.csv.

A tiny synthetic split and a fake transcriber stand in for the dataset and Whisper.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate as ev  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "configs" / "data.yaml"))
FS = 16000
REF = {"u1": "THE CAT SAT DOWN", "u2": "A DOG RAN FAR AWAY HOME"}   # 4 and 6 words


def make_split(tmp, fams=("purple", "black"), snrs=(0, 10)):
    """metadata.csv + clean targets for 2 utterances per family at each SNR."""
    d = tmp / "data" / "test_seen"
    d.mkdir(parents=True)
    rows, rng = [], np.random.default_rng(0)
    for fam in fams:
        for utt, text in REF.items():
            u = f"{fam}-{utt}"
            sf.write(d / f"{u}_clean.flac", 0.1 * rng.standard_normal(FS), FS, subtype="PCM_16")
            for s in snrs:
                rows.append({"id": f"{u}_snr{s:+d}", "utt_id": u, "transcript": text, "family": fam,
                             "snr_requested_db": f"{float(s)}", "clean_path": f"{u}_clean.flac"})
    with open(d / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return tmp / "data", rows


def write_outputs(tmp, method, rows, noise=0.05, n=FS):
    out = tmp / "outputs" / method / "test_seen"
    out.mkdir(parents=True, exist_ok=True)
    for r in rows:
        clean, _ = sf.read(tmp / "data" / "test_seen" / r["clean_path"])
        x = clean[:n] + noise * np.random.default_rng(len(r["id"])).standard_normal(len(clean[:n]))
        sf.write(out / f"{r['id']}.flac", x, FS, subtype="PCM_16")
    return tmp / "outputs"


class FakeASR:
    """Drops the last word at SNR 0 and is perfect at SNR 10; counts calls."""

    def __init__(self, rows):
        self.ref = {r["id"]: r["transcript"] for r in rows}
        self.calls = []

    def __call__(self, items):
        self.calls += [i for i, _ in items]
        return [self.ref[i].rsplit(" ", 1)[0] if i.endswith("_snr+0") else self.ref[i] for i, _ in items]


@pytest.fixture
def setup(tmp_path):
    data, rows = make_split(tmp_path)
    outputs = write_outputs(tmp_path, "raw", rows)
    return tmp_path, data, outputs, rows


def score(setup, asr=None, force=False, method="raw"):
    tmp, data, outputs, rows = setup
    asr = asr or FakeASR(rows)
    return ev.score_examples(method, "test_seen", CFG, data, outputs, asr, force=force), asr


def test_score_examples_counts_errors_per_example(setup):
    per, _ = score(setup)
    by = {p["id"]: p for p in per}
    assert (by["purple-u1_snr+0"]["errors"], by["purple-u1_snr+0"]["words"]) == (1, 4)
    assert (by["purple-u2_snr+10"]["errors"], by["purple-u2_snr+10"]["words"]) == (0, 6)
    assert by["black-u1_snr+0"]["family"] == "black" and by["black-u1_snr+0"]["snr_db"] == 0
    assert all(0 < p["stoi"] <= 1 and np.isfinite(p["si_sdr_pc"]) for p in per)


def test_group_results_family_snr_and_all(setup):
    # Catches: mean of per-utterance WERs (here 0.5*(1/4 + 1/6) = 0.208) instead of corpus WER
    # (2/10 = 0.2), or missing family=all rows.
    per, _ = score(setup)
    rows = ev.group_results("raw", "test_seen", per, CFG)
    key = {(r["family"], r["snr_db"]): r for r in rows}
    assert set(key) == {("black", 0), ("black", 10), ("purple", 0), ("purple", 10), ("all", 0), ("all", 10)}
    assert key[("purple", 0)]["wer"] == pytest.approx(2 / 10)
    assert (key[("purple", 0)]["n_utts"], key[("purple", 0)]["n_words"]) == (2, 10)
    assert key[("all", 0)]["wer"] == pytest.approx(4 / 20) and key[("all", 0)]["n_utts"] == 4
    assert key[("all", 10)]["wer"] == 0.0 and key[("all", 10)]["wer_ci_hi"] == 0.0
    r = key[("all", 0)]
    assert r["wer_ci_lo"] <= r["wer"] <= r["wer_ci_hi"]
    assert list(r) == ev.RESULT_FIELDS
    # FakeASR only drops words: all errors are deletions; the three rates sum to the WER.
    assert (r["sub_rate"], r["del_rate"], r["ins_rate"]) == (0.0, pytest.approx(0.2), 0.0)
    for r in rows:
        assert r["sub_rate"] + r["del_rate"] + r["ins_rate"] == pytest.approx(r["wer"])


def test_group_results_counts_insertions_and_substitutions(setup):
    class Chatty(FakeASR):     # one substitution and two insertions per utterance
        def __call__(self, items):
            return [("X " + self.ref[i].split(" ", 1)[1] + " LA LA") for i, _ in items]
    per, _ = score(setup, asr=Chatty(setup[3]))
    r = {(r["family"], r["snr_db"]): r for r in ev.group_results("raw", "test_seen", per, CFG)}[("all", 0)]
    assert r["n_words"] == 20 and r["n_utts"] == 4
    assert (r["sub_rate"], r["del_rate"], r["ins_rate"]) == (pytest.approx(4 / 20), 0.0, pytest.approx(8 / 20))


def test_transcripts_are_cached_and_force_redoes(setup):
    tmp, data, outputs, rows = setup
    _, asr = score(setup)
    assert len(asr.calls) == len(rows)
    assert (outputs / "raw" / "test_seen" / "transcripts.csv").exists()
    _, asr = score(setup)
    assert asr.calls == []                                   # all from the cache
    write_outputs(tmp, "raw", rows[:1], noise=0.2)           # one output changed on disk
    _, asr = score(setup)
    assert asr.calls == [rows[0]["id"]]
    _, asr = score(setup, force=True)
    assert len(asr.calls) == len(rows)


def test_missing_output_raises(setup):
    tmp, data, outputs, rows = setup
    (outputs / "raw" / "test_seen" / f"{rows[3]['id']}.flac").unlink()
    with pytest.raises(FileNotFoundError, match="1 of 8"):
        score(setup)


def test_output_length_mismatch_raises(setup):
    tmp, data, outputs, rows = setup
    write_outputs(tmp, "raw", rows[:1], n=FS - 160)
    with pytest.raises(ValueError, match="length"):
        score(setup)


def test_update_results_replaces_only_same_method_and_split(tmp_path):
    path = tmp_path / "results.csv"
    row = lambda m, s, f, w: dict(zip(ev.RESULT_FIELDS, [m, s, f, 0, 1, 4, w, w, w, 0.5, 1.0, 0, w, 0]))
    ev.update_results(path, [row("raw", "test_seen", "all", 0.1), row("raw", "test_unseen", "all", 0.2),
                             row("wiener", "test_seen", "all", 0.3)])
    ev.update_results(path, [row("raw", "test_seen", "all", 0.9)])
    got = {(r["method"], r["split"]): float(r["wer"]) for r in csv.DictReader(open(path))}
    assert got == {("raw", "test_seen"): 0.9, ("raw", "test_unseen"): 0.2, ("wiener", "test_seen"): 0.3}


def test_compare_is_paired_and_signed_b_minus_a(setup):
    tmp, data, outputs, rows = setup
    write_outputs(tmp, "better", rows)

    class Perfect(FakeASR):
        def __call__(self, items):
            return [self.ref[i] for i, _ in items]

    per_a, _ = score(setup)
    per_b, _ = score(setup, asr=Perfect(rows), method="better")
    cmp = {(r["family"], r["snr_db"]): r for r in ev.compare_methods("raw", per_a, "better", per_b, "test_seen", CFG)}
    r = cmp[("all", 0)]
    assert r["wer_a"] == pytest.approx(0.2) and r["wer_b"] == 0.0 and r["wer_diff"] == pytest.approx(-0.2)
    assert r["diff_ci_lo"] <= -0.2 + 1e-9 <= r["diff_ci_hi"] + 1e-9 and r["diff_ci_hi"] < 0
    assert cmp[("all", 10)]["diff_ci_lo"] == cmp[("all", 10)]["diff_ci_hi"] == 0.0


def test_compare_rejects_different_example_sets(setup):
    per_a, _ = score(setup)
    with pytest.raises(ValueError):
        ev.compare_methods("raw", per_a, "b", per_a[:-1], "test_seen", CFG)


def test_plot_wer_vs_snr_writes_figure(tmp_path):
    path = tmp_path / "results.csv"
    rows = [dict(zip(ev.RESULT_FIELDS, [m, s, "all", snr, 50, 900, w, w - 0.02, w + 0.02, 0.6, 1.0, 0, w, 0]))
            for m in ("raw", "wiener") for s in ("test_seen", "test_unseen")
            for snr, w in ((0, 0.7), (5, 0.4), (10, 0.2), (20, 0.07))]
    ev.update_results(path, rows)
    ev.plot_wer_vs_snr(path, tmp_path / "wer_vs_snr.png")
    assert (tmp_path / "wer_vs_snr.png").stat().st_size > 10_000


def test_groups_are_ordered_by_numeric_snr():
    # Catches: string-sorted SNR keys ("+020" < "-005" puts -5 dB last).
    per = [{"id": f"u{s}", "family": "purple", "snr_db": s, "errors": 0, "words": 1, "sub": 0, "del": 0, "ins": 0, "stoi": 1.0,
            "si_sdr_pc": 0.0} for s in (20, -5, 0, 10)]
    rows = ev.group_results("raw", "test_seen", per, CFG)
    assert [(r["family"], r["snr_db"]) for r in rows] == [("purple", s) for s in (-5, 0, 10, 20)] + \
        [("all", s) for s in (-5, 0, 10, 20)]


def test_identical_outputs_are_transcribed_once(setup):
    # channel_only writes the same audio for every SNR of an utterance: one ASR call per unique file.
    tmp, data, outputs, rows = setup
    import shutil
    d = outputs / "raw" / "test_seen"
    for r in rows:                                          # copy the snr+0 file over the snr+10 one
        if r["id"].endswith("_snr+10"):
            shutil.copy(d / f"{r['id'][:-len('_snr+10')]}_snr+0.flac", d / f"{r['id']}.flac")
    per, asr = score(setup)
    assert len(asr.calls) == len(rows) // 2
    by = {p["id"]: p for p in per}
    a, b = by["purple-u1_snr+0"], by["purple-u1_snr+10"]
    assert (a["stoi"], a["si_sdr_pc"], a["errors"]) == (b["stoi"], b["si_sdr_pc"], b["errors"])


# --- named runs: audio from one method folder, recognizer of the run's own ------------------

def test_named_run_reads_audio_from_other_method_and_caches_under_its_name(setup):
    tmp, data, outputs, rows = setup
    ev.register_run(outputs, "raw+lora", audio_from="raw", recognizer="whisper_lora")
    per, asr = score(setup, method="raw+lora")
    base, _ = score(setup)
    assert [p["errors"] for p in per] == [p["errors"] for p in base] and len(asr.calls) == len(rows)
    assert (outputs / "raw+lora" / "test_seen" / "transcripts.csv").exists()
    assert not list((outputs / "raw+lora" / "test_seen").glob("*.flac"))


def test_named_run_reuses_signal_metrics_of_its_audio(setup, monkeypatch):
    tmp, data, outputs, rows = setup
    score(setup)                                             # raw: computes and caches signal metrics
    ev.register_run(outputs, "raw+lora", audio_from="raw", recognizer="whisper_lora")
    monkeypatch.setattr(ev, "si_sdr_pc", lambda *a, **k: (_ for _ in ()).throw(AssertionError("recomputed")))
    per, _ = score(setup, method="raw+lora")
    assert len(per) == len(rows)


def test_register_run_conflict_raises(setup):
    tmp, data, outputs, rows = setup
    ev.register_run(outputs, "x", audio_from="raw", recognizer="whisper_lora")
    ev.register_run(outputs, "x", audio_from="raw", recognizer="whisper_lora")      # same: fine
    with pytest.raises(ValueError):
        ev.register_run(outputs, "x", audio_from="raw", recognizer="whisper_lora_2k")
    assert ev.read_run(outputs, "x")["recognizer"] == "whisper_lora" and ev.read_run(outputs, "raw") is None


def test_named_run_redoes_transcript_when_audio_changes(setup):
    tmp, data, outputs, rows = setup
    ev.register_run(outputs, "raw+lora", audio_from="raw", recognizer="whisper_lora")
    score(setup, method="raw+lora")
    write_outputs(tmp, "raw", rows[:1], noise=0.2)           # change one source file
    _, asr = score(setup, method="raw+lora")
    assert asr.calls == [rows[0]["id"]]


def test_compare_resolves_named_runs(setup, monkeypatch):
    tmp, data, outputs, rows = setup
    ev.register_run(outputs, "raw+lora", audio_from="raw", recognizer="whisper_lora")
    seen = []
    monkeypatch.setattr(ev, "recognizer_asr", lambda cfg, name: seen.append(name) or FakeASR(rows))
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--compare", "raw", "raw+lora", "--splits", "test_seen",
                                      "--data", str(data), "--outputs", str(outputs),
                                      "--results", str(tmp / "results.csv")])
    ev.main()
    assert seen == ["whisper", "whisper_lora"]
    assert (tmp / "compare_raw_vs_raw+lora.csv").exists()


def test_transcribe_uses_given_model():
    sys.path.insert(0, str(ROOT))
    from src.asr import transcribe

    class M:
        def transcribe(self, a, **kw):
            assert kw["temperature"] == 0.0 and kw["language"] == "en" and kw["condition_on_previous_text"] is False
            return {"text": f"n{len(a)}"}
    assert transcribe([np.zeros(5), np.zeros(7)], CFG, model=M()) == ["n5", "n7"]


# --- named run reading all hydrophones of _rx (array recognizers) -------------------------------

def test_named_run_rx_feeds_all_hydrophones_and_scores_signal_on_h0(setup):
    tmp, data, outputs, rows = setup
    d = data / "test_seen"
    meta = list(csv.DictReader(open(d / "metadata.csv")))
    for m in meta:
        clean, _ = sf.read(d / m["clean_path"])
        rx = np.stack([clean + 0.01 * k for k in range(4)], axis=1) * np.array([1, -1, 1, -1])
        sf.write(d / f"{m['id']}_rx.flac", rx, FS, subtype="PCM_16")
        m["rx_path"] = f"{m['id']}_rx.flac"
    with open(d / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(meta)
    ev.register_run(outputs, "arr", audio_from="rx", recognizer="whisper_lora_array_2k")
    shapes = []

    class Shape(FakeASR):
        def __call__(self, items):
            shapes.extend(a.shape for _, a in items)
            return super().__call__(items)
    per, _ = score(setup, asr=Shape(rows), method="arr")
    assert shapes and all(s == (FS, 4) for s in shapes)
    assert all(np.isfinite(p["stoi"]) for p in per)
    assert (outputs / "arr" / "test_seen" / "transcripts.csv").exists()


def test_named_run_rx_h0copy_repeats_hydrophone_0(setup):
    tmp, data, outputs, rows = setup
    test_named_run_rx_feeds_all_hydrophones_and_scores_signal_on_h0(setup)       # writes the rx files
    ev.register_run(outputs, "arr_h0", audio_from="rx_h0copy", recognizer="whisper_lora_array_2k")
    got = []

    class Grab(FakeASR):
        def __call__(self, items):
            got.extend(a for _, a in items)
            return super().__call__(items)
    score(setup, asr=Grab(rows), method="arr_h0")
    assert got and all(a.shape == (FS, 4) and np.array_equal(a[:, 1], a[:, 0]) and np.array_equal(a[:, 3], a[:, 0])
                       for a in got)


# --- rx + delay_and_sum as a 5th channel (whisper_lora_array_das_2k / dasanchor) -----------------

def _rx_das(setup, mode, das_len=FS):
    """Writes rx files (via the rx test) and delay_and_sum outputs; registers a run with audio_from=mode."""
    tmp, data, outputs, rows = setup
    if not (outputs / "arr").exists():
        test_named_run_rx_feeds_all_hydrophones_and_scores_signal_on_h0(setup)
    write_outputs(tmp, "delay_and_sum", rows, noise=0.02, n=das_len)
    ev.register_run(outputs, mode, audio_from=mode, recognizer="whisper_lora_array_das_2k")
    got = {}

    class Grab(FakeASR):
        def __call__(self, items):
            got.update((i, a) for i, a in items)
            return super().__call__(items)
    per, _ = score(setup, asr=Grab(rows), method=mode)
    return per, got


def _rx_and_das(setup, i):
    tmp, data, outputs, rows = setup
    rx = sf.read(data / "test_seen" / f"{i}_rx.flac", dtype="int16")[0].astype(np.float32) / 32768.0
    das = sf.read(outputs / "delay_and_sum" / "test_seen" / f"{i}.flac", dtype="int16")[0].astype(np.float32) / 32768.0
    return rx, das


def test_rx_das_appends_delay_and_sum_as_5th_channel(setup):
    per, got = _rx_das(setup, "rx_das")
    assert len(got) == len(setup[3])
    for i, a in got.items():
        rx, das = _rx_and_das(setup, i)
        assert a.shape == (FS, 5) and a.dtype == np.float32
        assert np.array_equal(a[:, :4], rx) and np.array_equal(a[:, 4], das)
    assert all(np.isfinite(p["stoi"]) for p in per)


def test_rx_das_controls(setup):
    for mode, want in (("rx_das_dascopy", lambda rx, das: np.column_stack([rx, rx[:, 0]])),
                       ("rx_das_h0copy", lambda rx, das: np.repeat(rx[:, :1], 5, axis=1)),
                       ("rx_das_das123", lambda rx, das: np.column_stack([rx[:, :1], np.repeat(das[:, None], 4, axis=1)]))):
        _, got = _rx_das(setup, mode)
        for i, a in got.items():
            assert np.array_equal(a, want(*_rx_and_das(setup, i))), mode


def test_rx_das_length_mismatch_raises(setup):
    with pytest.raises(ValueError, match="length"):
        _rx_das(setup, "rx_das", das_len=FS - 160)


def test_rx_das_redoes_transcript_when_das_changes(setup):
    tmp, data, outputs, rows = setup
    _rx_das(setup, "rx_das")
    write_outputs(tmp, "delay_and_sum", rows, noise=0.03)
    per, asr = score(setup, method="rx_das")
    assert sorted(asr.calls) == sorted(r["id"] for r in rows)


def test_feoff_recognizer_drops_front_end(monkeypatch):
    import types
    import whisper
    import src.lora as lora
    import src.asr as asr_mod
    import src.array_frontend as af
    calls = {}
    monkeypatch.setattr(whisper, "load_model", lambda *a, **k: object())
    monkeypatch.setattr(lora, "load_adapter", lambda m, ck, device, allow_frontend=False:
                        calls.setdefault("load", (str(ck), allow_frontend)) and {"frontend": {"x": 1}, "step": 1})
    monkeypatch.setattr(af, "load_frontend", lambda *a: calls.setdefault("fe", True))
    monkeypatch.setattr(asr_mod, "transcribe", lambda audios, cfg, model=None:
                        [f"shape{np.asarray(a).shape}" for a in audios])
    cfg = {**CFG, "evaluation": {**CFG["evaluation"], "recognizers": {"lora_x": "/abs/ck.pt"}}}
    ev._RECOGNIZERS.pop("lora_x_feoff", None)
    out = ev.recognizer_asr(cfg, "lora_x_feoff")([("a", np.zeros(7))])
    assert out == ["shape(7,)"] and calls["load"] == ("/abs/ck.pt", True) and "fe" not in calls


def _update_many(args):
    path, tag = args
    import evaluate as e
    for k in range(150):
        e.update_results(path, [{f: (f"{tag}{k}" if f == "method" else "test_seen" if f == "split" else
                                     "all" if f == "family" else "0") for f in ev.RESULT_FIELDS}])


def test_update_results_is_safe_across_processes(tmp_path):
    """Two scoring jobs running at once must not drop each other's rows (read-modify-write under a lock)."""
    import multiprocessing as mp
    path = tmp_path / "results.csv"
    with mp.get_context("spawn").Pool(4) as pool:
        pool.map(_update_many, [(path, t) for t in "abcd"])
    got = {r["method"] for r in csv.DictReader(open(path))}
    assert got == {f"{t}{k}" for t in "abcd" for k in range(150)}


def test_recognizer_checkpoint_resolves_feoff_suffix():
    recs = {"lora_x": "ck/a.pt", "lora_y_feoff": "ck/explicit.pt"}
    assert ev.recognizer_checkpoint(recs, "whisper") is None
    assert ev.recognizer_checkpoint(recs, "lora_x") == "ck/a.pt"
    assert ev.recognizer_checkpoint(recs, "lora_x_feoff") == "ck/a.pt"
    assert ev.recognizer_checkpoint(recs, "lora_y_feoff") == "ck/explicit.pt"
    with pytest.raises(KeyError):
        ev.recognizer_checkpoint(recs, "nope_feoff")


# --- rx + delay_and_sum + demucs_m4_aligned (whisper_lora_fusion_2k) ------------------------------

def test_rx_das_m4a_six_channels_in_order_and_controls(setup):
    tmp, data, outputs, rows = setup
    write_outputs(tmp, "demucs_m4_aligned", rows, noise=0.04)
    for mode, want in (("rx_das_m4a", lambda rx, d, m: np.column_stack([rx, d, m])),
                       ("rx_das_m4a_demucs2das", lambda rx, d, m: np.column_stack([rx, d, d])),
                       ("rx_das_m4a_das123", lambda rx, d, m: np.column_stack([rx[:, :1], np.repeat(d[:, None], 4, 1), m]))):
        _, got = _rx_das(setup, mode)
        assert got, mode
        for i, a in got.items():
            rx, d = _rx_and_das(setup, i)
            m = sf.read(outputs / "demucs_m4_aligned" / "test_seen" / f"{i}.flac", dtype="int16")[0].astype(np.float32) / 32768.0
            assert a.shape == (FS, 6) and np.array_equal(a, want(rx, d, m)), mode


def test_rx_das_m4a_missing_demucs_raises(setup):
    with pytest.raises(FileNotFoundError, match="demucs_m4_aligned"):
        _rx_das(setup, "rx_das_m4a")


# --- aligned 4-channel input (whisper_lora_cbf_2k) ------------------------------------------------

def test_rx_aligned_reads_aligned_folder_and_h0copy(setup, monkeypatch):
    tmp, data, outputs, rows = setup
    al = tmp / "aligned4"
    (al / "test_seen").mkdir(parents=True)
    for n, r in enumerate(rows):
        x = np.stack([0.01 * (k + 1) * np.sin(np.arange(FS) / (5 + k + n)) for k in range(4)], axis=1)
        sf.write(al / "test_seen" / f"{r['id']}.flac", x, FS, subtype="PCM_16")
    cfg = {**CFG, "evaluation": {**CFG["evaluation"], "aligned_root": str(al)}}
    for mode in ("rx_aligned", "rx_aligned_h0copy"):
        ev.register_run(outputs, mode, audio_from=mode, recognizer="whisper_lora_cbf_2k")
        got = {}

        class Grab(FakeASR):
            def __call__(self, items):
                got.update(items)
                return super().__call__(items)
        ev.score_examples(mode, "test_seen", cfg, data, outputs, Grab(rows))
        for i, a in got.items():
            x = sf.read(al / "test_seen" / f"{i}.flac", dtype="int16")[0].astype(np.float32) / 32768.0
            want = x if mode == "rx_aligned" else np.repeat(x[:, :1], 4, axis=1)
            assert a.shape == (FS, 4) and np.array_equal(a, want), mode
        assert len(got) == len(rows)


def test_winit_recognizer_resets_frontend_weights(monkeypatch):
    import whisper
    import src.lora as lora
    import src.asr as asr_mod
    import src.array_frontend as af
    calls = []

    class FE:
        def reset_weights(self):
            calls.append("reset")
    monkeypatch.setattr(whisper, "load_model", lambda *a, **k: object())
    monkeypatch.setattr(lora, "load_adapter", lambda m, ck, device, allow_frontend=False: {"frontend": {"x": 1}, "step": 1})
    monkeypatch.setattr(af, "load_frontend", lambda *a: FE())
    monkeypatch.setattr(af, "array_transcribe_mel", lambda fe: __import__("contextlib").nullcontext())
    monkeypatch.setattr(asr_mod, "transcribe", lambda audios, cfg, model=None: ["ok" for _ in audios])
    cfg = {**CFG, "evaluation": {**CFG["evaluation"], "recognizers": {"cbf": "/abs/ck.pt"}}}
    ev._RECOGNIZERS.pop("cbf_winit", None)
    assert ev.recognizer_asr(cfg, "cbf_winit")([("a", np.zeros((7, 4)))]) == ["ok"] and calls == ["reset"]
    assert ev.recognizer_checkpoint(cfg["evaluation"]["recognizers"], "cbf_winit") == "/abs/ck.pt"
