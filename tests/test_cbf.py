"""whisper_lora_cbf_2k: aligned 4-channel inputs (scripts/align_rx.py), learned complex STFT-domain beamformer."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import align_rx  # noqa: E402
import train_whisper_lora as tw  # noqa: E402
from src import cbf_frontend as cb  # noqa: E402
from src.enhance import align_channels  # noqa: E402

whisper = pytest.importorskip("whisper")
AC = {"max_lag_ms": 10.0}


@pytest.fixture
def tiny(tmp_path):
    rng = np.random.default_rng(0)
    d = tmp_path / "val"
    d.mkdir()
    rows = []
    for i in range(2):
        s = rng.standard_normal(8000 + 400 * i) * 0.1
        rx = np.stack([s, -np.roll(s, 3), np.roll(s, -5), 0.5 * s], axis=1)
        sf.write(d / f"u{i}_rx.flac", rx, 16000, subtype="PCM_16")
        rows.append({"id": f"u{i}", "transcript": "HELLO", "rx_path": f"u{i}_rx.flac", "align_fail": "False",
                     "snr_requested_db": "5.0"})
    with open(d / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return tmp_path


def test_align_rx_matches_align_channels(tiny, tmp_path):
    out = tmp_path / "al"
    n = align_rx.align_split(tiny, "val", out, AC, 16000, workers=1)
    assert n["written"] == 2 and n["clipped_samples"] == 0
    rx = sf.read(tiny / "val" / "u1_rx.flac")[0]
    ref = np.clip(np.round(align_channels(rx, 16000, AC) * 32768), -32768, 32767).astype(np.int16)
    got = sf.read(out / "val" / "u1.flac", dtype="int16")[0]
    assert got.shape == rx.shape and np.array_equal(got, ref)
    assert np.array_equal(got[:, 0], sf.read(tiny / "val" / "u1_rx.flac", dtype="int16")[0][:, 0])
    assert align_rx.align_split(tiny, "val", out, AC, 16000, workers=1)["written"] == 0       # skips existing


def test_read_split_rx_root(tiny, tmp_path):
    out = tmp_path / "al"
    align_rx.align_split(tiny, "val", out, AC, 16000, workers=1)
    lc = {"data_root": str(tiny), "hydrophones": [0, 1, 2, 3], "rx_root": str(out)}
    items, _ = tw.read_split(lc, "val", False)
    assert items[1][2].shape == (8400, 4) and items[1][2].dtype == np.int16
    assert np.array_equal(items[1][2], sf.read(out / "val" / "u1.flac", dtype="int16")[0])


def _audio(c=4, n=8000, seed=0):
    return (np.random.default_rng(seed).standard_normal((c, n)) * 0.05).astype(np.float32)


def test_whisper_stft_and_mel_equal_whisper_log_mel():
    x = torch.from_numpy(_audio(1)[0])
    spec = cb.whisper_stft(x[None], padding=480000)
    assert spec.shape == (1, 201, 3050) and spec.is_complex()
    assert torch.equal(cb.mel_from_spec(spec[0]), whisper.log_mel_spectrogram(x, padding=480000))


def _fe(**k):
    torch.manual_seed(0)
    return cb.CBFFrontEnd(**k).eval()


def test_cbf_init_is_mean_of_channels():
    x = torch.from_numpy(_audio())
    spec = cb.whisper_stft(x, padding=480000)
    fe = _fe()
    with torch.no_grad():
        y = fe(spec[None], n_frames=[8000 // 160])[0]
    assert torch.equal(y, cb.mel_from_spec(spec.mean(0)))
    torch.testing.assert_close(y, whisper.log_mel_spectrogram(x.mean(0), padding=480000), atol=1e-4, rtol=0)


def _open(fe):
    with torch.no_grad():
        fe.out_proj.weight.normal_(0, 0.05)


def test_cbf_frame_slicing_is_exact_on_zero_padding():
    x = torch.from_numpy(_audio())
    spec = cb.whisper_stft(x, padding=480000)
    fe = _fe()
    _open(fe)
    with torch.no_grad():
        a = fe(spec[None], n_frames=[8000 // 160])
        b = fe(spec[None])                                 # no slicing
    torch.testing.assert_close(a, b, atol=1e-5, rtol=0)   # GEMM kernels differ by row count (last-bit rounding)


def test_cbf_weights_init_and_complex_combination():
    x = torch.from_numpy(_audio())
    spec = cb.whisper_stft(x)
    fe = _fe()
    _open(fe)
    with torch.no_grad():
        y = fe(spec[None], record=True)[0]
        w = fe.last_weights[0]                              # (C, 201, F) complex
        assert w.is_complex() and w.shape == spec.shape
        torch.testing.assert_close(y, cb.mel_from_spec((w * spec).sum(0)))
    fe.reset_weights()
    with torch.no_grad():
        fe(spec[None], record=True)
    assert torch.equal(fe.last_weights, torch.full_like(fe.last_weights, 0.25))


def test_cbf_phase_features_use_h0_reference():
    x = torch.from_numpy(_audio())
    spec = cb.whisper_stft(x)
    f = cb.CBFFrontEnd.features(spec[None])                  # (B, F, C, 3 * 201)
    assert f.shape == (1, spec.shape[-1], 4, 603)
    torch.testing.assert_close(f[0, :, 0, 201:402], torch.ones(spec.shape[-1], 201))      # cos 0
    torch.testing.assert_close(f[0, :, 0, 402:], torch.zeros(spec.shape[-1], 201))        # sin 0


def test_cbf_gradients_and_roundtrip():
    from src.array_frontend import load_frontend, save_state
    fe = cb.CBFFrontEnd().train()
    spec = cb.whisper_stft(torch.from_numpy(_audio()))
    fe(spec[None]).pow(2).mean().backward()
    assert fe.out_proj.weight.grad.abs().sum() > 0
    fe2 = load_frontend(save_state(fe.eval()), "cpu")
    with torch.no_grad():
        assert isinstance(fe2, cb.CBFFrontEnd) and torch.equal(fe(spec[None]), fe2(spec[None]))


def test_cbf_transcribe_mel_path():
    from src.array_frontend import array_transcribe_mel
    x = _audio(n=8000)
    fe = _fe()
    _open(fe)
    with array_transcribe_mel(fe):
        out = sys.modules["whisper.transcribe"].log_mel_spectrogram(x, 80, padding=480000).cpu()
    spec = cb.whisper_stft(torch.from_numpy(x), padding=480000)
    with torch.no_grad():
        assert torch.equal(out, fe(spec[None], n_frames=[8000 // 160])[0])
    with array_transcribe_mel(fe), pytest.raises(ValueError):
        sys.modules["whisper.transcribe"].log_mel_spectrogram(x[:1], 80, padding=480000)


def test_batch_tensors_spec_and_loss_accepts_complex():
    rng = np.random.default_rng(1)
    items = [("a", "hello", (rng.standard_normal((4000, 4)) * 1000).astype(np.int16))]
    tok = whisper.tokenizer.get_tokenizer(False, language="en", task="transcribe")
    spec, _, _, nf = tw.batch_tensors(items, tok, 16000, rng, 1.0, "cpu", with_frames=True, spec=True)
    assert spec.shape == (1, 4, 201, 3000) and spec.is_complex() and int(nf[0]) == 25
    lc = {"hydrophones": [0, 1, 2, 3], "array_frontend": {"kind": "cbf", "d": 64, "layers": 2, "heads": 2,
                                                           "ff": 256, "dropout": 0.1, "lr": 1e-4}}
    fe = tw.make_frontend(lc, "cpu")
    assert isinstance(fe, cb.CBFFrontEnd) and tw.frontend_kind(lc) == "cbf"
    assert fe(spec, n_frames=nf).shape == (1, 80, 3000)


def test_control_inputs_cbf():
    assert tw.control_modes_cbf() == ["normal", "copy_h0_all", "weights_init"]


def test_fairness_cbf(tiny, tmp_path, monkeypatch):
    out = tmp_path / "al"
    align_rx.align_split(tiny, "val", out, AC, 16000, workers=1)
    seen = {}

    def fake_all(m, items, cfg, frontend=None):
        seen.setdefault("calls", []).append((frontend is not None, [rx.shape for _, _, rx in items]))
        return ["hello"] * len(items)

    monkeypatch.setattr(tw, "load_base", lambda cfg, dev: torch.nn.Linear(2, 2))
    monkeypatch.setattr(tw, "apply_lora", lambda m, lc: [])
    monkeypatch.setattr(tw, "set_lora_enabled", lambda m, on: None)
    monkeypatch.setattr(tw, "transcribe_all", fake_all)
    lc = {"data_root": str(tiny), "hydrophones": [0, 1, 2, 3], "rx_root": str(out), "seed": 0,
          "checkpoints": str(tmp_path / "ck"), "fairness_reference_wer": 0.25357,
          "array_frontend": {"kind": "cbf", "d": 64, "layers": 2, "heads": 2, "ff": 256, "dropout": 0.1, "lr": 1e-4}}
    res = tw.fairness({}, lc, "cpu")
    assert seen["calls"][0] == (False, [(8000,), (8400,)])                 # plain model on the mean of aligned
    assert seen["calls"][-1][0] is True                                     # front end at init, 4 channels
    assert res["mel_max_abs_diff"] < 1e-3 and res["pass"] and res["das_plain_reference_wer"] == 0.25357
    assert "frontend_init_vs_das_points" in res


def test_controls_cbf_runs_modes_and_weight_stats(tiny, tmp_path, monkeypatch):
    from src.array_frontend import save_state
    import src.lora
    out = tmp_path / "al"
    align_rx.align_split(tiny, "val", out, AC, 16000, workers=1)
    ckd = tmp_path / "ck"
    ckd.mkdir()
    torch.manual_seed(0)
    fe = cb.CBFFrontEnd()
    _open(fe)
    monkeypatch.setattr(tw, "load_base", lambda cfg, dev: torch.nn.Linear(2, 2))
    monkeypatch.setattr(src.lora, "load_adapter", lambda m, p, device=None, allow_frontend=False:
                        {"step": 248, "val_wer": 0.0, "frontend": save_state(fe)})
    used = []

    def fake_all(m, items, cfg, frontend=None):
        used.append(float(frontend.out_proj.weight.abs().sum()))
        return ["hello"] * len(items)

    monkeypatch.setattr(tw, "transcribe_all", fake_all)
    lc = {"data_root": str(tiny), "hydrophones": [0, 1, 2, 3], "rx_root": str(out), "checkpoints": str(ckd),
          "array_frontend": {"kind": "cbf"}}
    res = tw.controls_cbf({}, lc, "cpu")
    assert set(["normal", "copy_h0_all", "weights_init"]) <= set(res) and res["reload_reproduces_logged"]
    assert used[0] > 0 and used[1] > 0 and used[2] == 0                     # weights_init: zeroed deltas
    assert len(res["weight_stats"]["mean_abs_w"]) == 4 and (ckd / "controls.json").exists()
