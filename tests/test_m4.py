"""P3a (all M = 4 hydrophones): widened first conv, multi-channel level tie, data loading,
gradient accumulation equal to the full batch, multi-channel inference."""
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
import train_demucs as td  # noqa: E402


@pytest.fixture(scope="module")
def dns64():
    pytest.importorskip("denoiser")
    from denoiser import pretrained
    return pretrained.dns64().eval()


def test_widened_conv_shape_and_param_count(dns64):
    import copy
    base_n = sum(p.numel() for p in dns64.parameters())
    m = td.widen_first_conv(copy.deepcopy(dns64), 4)
    w0, w = dns64.encoder[0][0].weight, m.encoder[0][0].weight
    assert w.shape == (w0.shape[0], 4, w0.shape[2])
    assert m.chin == 4
    torch.testing.assert_close(w, w0.repeat(1, 4, 1) / 4)
    torch.testing.assert_close(m.encoder[0][0].bias, dns64.encoder[0][0].bias)
    assert sum(p.numel() for p in m.parameters()) == base_n + 3 * w0.shape[0] * w0.shape[2]


def test_widened_model_on_identical_channels_equals_mono_model(dns64):
    # copy / 4 means the widened conv sees the channel mean; Demucs normalizes by the mean's std
    import copy
    m = td.widen_first_conv(copy.deepcopy(dns64), 4).eval()
    x = torch.randn(2, 1, 16000) * 0.05
    with torch.no_grad():
        torch.testing.assert_close(m(x.repeat(1, 4, 1)), dns64(x), atol=1e-5, rtol=1e-4)


def test_level_tie_multichannel_returns_mono_at_input_rms():
    inner = lambda x: x[:, :1] * 7.0 + 0.1                     # any mono output
    x = torch.randn(3, 4, 1000)
    x[:, 2] *= 3.0
    y = td.LevelTied(inner)(x)
    assert y.shape == (3, 1, 1000)
    rms_in = x.pow(2).mean(dim=(1, 2)).sqrt()                   # RMS over all M channels
    torch.testing.assert_close(y.pow(2).mean(dim=(1, 2)).sqrt(), rms_in, rtol=1e-4, atol=1e-6)


def test_level_tie_mono_unchanged():
    inner = lambda x: x * 0.5
    x = torch.randn(2, 1, 500)
    y = td.LevelTied(inner)(x)
    torch.testing.assert_close(y, x * (x.pow(2).mean(-1, keepdim=True).sqrt()
                                       / ((0.5 * x).pow(2).mean(-1, keepdim=True).sqrt() + 1e-8)) * 0.5)


@pytest.fixture
def tiny_split(tmp_path):
    d = tmp_path / "train"
    d.mkdir()
    rows = []
    rng = np.random.default_rng(0)
    for i, fail in enumerate([False, True, False]):
        uid = f"u{i}"
        rx = (rng.standard_normal((800, 4)) * 0.1)
        rx[:, 1] = 0.25          # distinguishable hydrophone
        sf.write(d / f"{uid}_rx.flac", rx, 16000, subtype="PCM_16")
        sf.write(d / f"{uid}_clean.flac", rng.standard_normal(800) * 0.1, 16000, subtype="PCM_16")
        rows.append({"id": uid, "transcript": "x", "rx_path": f"{uid}_rx.flac",
                     "clean_path": f"{uid}_clean.flac", "align_fail": str(fail)})
    with open(d / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return tmp_path


def test_load_split_all_hydrophones_and_exclude_flagged(tiny_split):
    cfg = {"train": {"hydrophone": 0, "hydrophones": [0, 1, 2, 3], "exclude_flagged": True}}
    items = td.load_split(cfg, tiny_split, "train")
    assert [it[0] for it in items] == ["u0", "u2"]
    assert items[0][2].shape == (800, 4) and items[0][2].dtype == np.int16
    assert np.all(items[0][2][:, 1] == int(round(0.25 * 32768)))


def test_load_split_default_is_unchanged(tiny_split):
    items = td.load_split({"train": {"hydrophone": 0}}, tiny_split, "train")
    assert [it[0] for it in items] == ["u0", "u1", "u2"] and items[0][2].ndim == 1


def test_crop_pair_multichannel_same_offset():
    rx = np.arange(40).reshape(10, 4) * np.array([1, 10, 100, 1000])
    clean = np.arange(10)
    r, c = td.crop_pair(rx, clean, 4, np.random.default_rng(3))
    assert r.shape == (4, 4) and np.array_equal(r[:, 0] // 4, c)
    r, c = td.crop_pair(rx, clean, 12, np.random.default_rng(3))         # zero-pad
    assert r.shape == (12, 4) and np.all(r[10:] == 0) and len(c) == 12


def test_accumulated_step_gradient_equals_full_batch():
    torch.manual_seed(0)
    lin = torch.nn.Linear(5, 1)
    x, y = torch.randn(7, 5), torch.randn(7, 1)
    loss_of = lambda sl: (lambda l: (l, None, l))(((lin(x[sl]) - y[sl]) ** 2).mean())
    lin.zero_grad()
    loss_of(slice(0, 7))[0].backward()
    g_full = [p.grad.clone() for p in lin.parameters()]
    opt = torch.optim.SGD(lin.parameters(), lr=0.0)            # lr 0: inspect grads, weights unchanged
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    skipped, (loss, _, _) = td.scaler_step_accum(scaler, opt, loss_of, n=7, micro=3)
    assert not skipped
    for p, g in zip(lin.parameters(), g_full):
        torch.testing.assert_close(p.grad, g)
    torch.testing.assert_close(loss, loss_of(slice(0, 7))[0].detach())


def test_enhance_full_multichannel(dns64):
    import copy
    m = td.LevelTied(td.widen_first_conv(copy.deepcopy(dns64), 4)).eval()
    x = (np.random.default_rng(1).standard_normal((3000, 4)) * 0.05).astype(np.float32)
    y = td.enhance_full(m, x, "cpu")
    assert y.shape == (3000,)


# --- train() end to end (tiny Demucs, CPU) ----------------------------------------------------

@pytest.fixture
def tiny_run(tmp_path):
    import yaml
    sys.path.insert(0, str(ROOT / "tests"))
    from test_train import make_split
    make_split(tmp_path, "train", 4)
    make_split(tmp_path, "val", 2)
    cfg = yaml.safe_load(open(ROOT / "configs" / "data.yaml"))
    cfg["train"].update(crop_s=0.5, batch_size=4, val_wer_every=1, val_wer_n=2,
                        checkpoints=str(tmp_path / "ckpt"), log=str(tmp_path / "log.csv"))
    return tmp_path, cfg


def _tiny():
    from denoiser.demucs import Demucs
    torch.manual_seed(0)
    return Demucs(hidden=4, depth=2, resample=1)


def _train(tmp, cfg, epochs):
    return td.train(cfg, tmp / "data", max_epochs=epochs, model_fn=_tiny,
                    asr=lambda its: ["hello world"] * len(its), device="cpu")


def test_train_all_hydrophones_widens_model_and_resumes(tiny_run):
    tmp, cfg = tiny_run
    cfg["train"]["hydrophones"] = [0, 1, 2, 3]
    _train(tmp, cfg, 1)
    _train(tmp, cfg, 2)
    st = torch.load(tmp / "ckpt" / "latest.pt", weights_only=False)
    assert st["epoch"] == 2 and st["model"]["encoder.0.0.weight"].shape[1] == 4
    log = list(csv.DictReader(open(tmp / "log.csv")))
    assert [r["epoch"] for r in log] == ["0", "1", "2"] and all(float(r["val_loss"]) > 0 for r in log)


def test_train_micro_batches_match_full_batch(tiny_run, monkeypatch):
    tmp, cfg = tiny_run
    _train(tmp, cfg, 1)
    full = torch.load(tmp / "ckpt" / "latest.pt", weights_only=False)["model"]
    import shutil
    shutil.rmtree(tmp / "ckpt")
    (tmp / "log.csv").unlink()
    cfg["train"]["micro_batch"] = 2
    calls, real = [], td.scaler_step_accum
    monkeypatch.setattr(td, "scaler_step_accum", lambda *a, **k: calls.append(k.get("micro")) or real(*a, **k))
    _train(tmp, cfg, 1)
    assert calls == [2]                                  # 4 train utterances = 1 batch of 4, as 2 x 2
    acc = torch.load(tmp / "ckpt" / "latest.pt", weights_only=False)["model"]
    for k in full:
        torch.testing.assert_close(acc[k], full[k], rtol=1e-4, atol=1e-6)
    log = list(csv.DictReader(open(tmp / "log.csv")))
    assert log[-1]["batch_size"] == "4"
