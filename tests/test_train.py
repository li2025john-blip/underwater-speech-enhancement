"""Block 3 fine-tuning pieces: MR-STFT magnitude loss, paired crops, fixed val crops, resume."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import train_demucs as td  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "configs" / "data.yaml"))
FS = 16000


def test_mrstft_loss_zero_for_identical_and_positive_otherwise():
    x = torch.randn(2, FS)
    assert td.mrstft_loss(x, x, CFG["train"]).item() == pytest.approx(0.0, abs=1e-5)
    assert td.mrstft_loss(x + 0.3 * torch.randn(2, FS), x, CFG["train"]).item() > 0.1


def test_mrstft_loss_ignores_phase_but_not_magnitude():
    # Magnitude-only: rotating the analytic signal by 90 degrees (what carrier phase drift does) or
    # a 3-sample shift costs a small fraction of what unrelated audio costs (measured ~0.45 and ~0.3
    # vs ~4.1), while reshaping the spectrum costs more than unrelated audio. Catches a waveform (L1)
    # term: it would add ~1.1 to the rotated case (ratio ~0.3).
    from scipy.signal import hilbert
    tc = CFG["train"]
    x = torch.randn(1, 2 * FS)
    rotated = torch.from_numpy(np.real(1j * hilbert(x[0].numpy()))).float()[None]
    shifted = torch.roll(x, 3, dims=-1)
    lowpassed = torch.from_numpy(np.convolve(x[0].numpy(), np.ones(8) / 8, "same")).float()[None]
    unrelated = td.mrstft_loss(torch.randn(1, 2 * FS), x, tc).item()
    assert td.mrstft_loss(rotated, x, tc).item() < 0.15 * unrelated
    assert td.mrstft_loss(shifted, x, tc).item() < 0.15 * unrelated
    assert td.mrstft_loss(lowpassed, x, tc).item() > unrelated


def test_mrstft_loss_is_scale_invariant_with_rms_normalize():
    x, y = torch.randn(2, FS), torch.randn(2, FS)
    a = td.mrstft_loss(3.0 * y, x, CFG["train"]).item()
    assert a == pytest.approx(td.mrstft_loss(y, x, CFG["train"]).item(), rel=1e-4)


def test_mrstft_loss_has_gradient():
    est = torch.randn(1, FS, requires_grad=True)
    td.mrstft_loss(est, torch.randn(1, FS), CFG["train"]).backward()
    assert est.grad is not None and torch.isfinite(est.grad).all() and est.grad.abs().sum() > 0


def test_crop_pair_uses_the_same_offset():
    rx, clean = np.arange(100000, dtype=np.float32), np.arange(100000, dtype=np.float32) * 2
    r, c = td.crop_pair(rx, clean, 64000, np.random.default_rng(0))
    assert len(r) == len(c) == 64000 and np.array_equal(c, 2 * r)


def test_crop_pair_zero_pads_short_utterances():
    r, c = td.crop_pair(np.ones(1000, np.float32), np.ones(1000, np.float32), 4000, np.random.default_rng(0))
    assert len(r) == len(c) == 4000 and r[:1000].sum() == 1000 and r[1000:].sum() == 0


def test_crop_pair_offsets_vary_with_rng_and_repeat_with_seed():
    x = np.arange(100000, dtype=np.float32)
    starts = {td.crop_pair(x, x, 64000, np.random.default_rng(s))[0][0] for s in range(10)}
    assert len(starts) > 5
    assert td.crop_pair(x, x, 64000, np.random.default_rng(3))[0][0] == td.crop_pair(x, x, 64000, np.random.default_rng(3))[0][0]


# --- tiny end-to-end: one epoch, then resume to the second -----------------------------------

def make_split(tmp, split, n):
    d = tmp / "data" / split
    d.mkdir(parents=True)
    rows = []
    rng = np.random.default_rng(len(split))
    for k in range(n):
        u = f"{split}{k}"
        clean = 0.05 * rng.standard_normal(FS + 500 * k)
        rx = np.stack([clean + 0.02 * rng.standard_normal(len(clean)) for _ in range(4)], axis=1)
        sf.write(d / f"{u}_clean.flac", clean, FS, subtype="PCM_16")
        sf.write(d / f"{u}_rx.flac", rx, FS, subtype="PCM_16")
        sf.write(d / f"{u}_gap.flac", 0.02 * rng.standard_normal((3040, 4)), FS, subtype="PCM_16")
        rows.append({"id": u, "utt_id": u, "transcript": "HELLO WORLD", "rx_path": f"{u}_rx.flac",
                     "clean_path": f"{u}_clean.flac", "gap_path": f"{u}_gap.flac"})
    with open(d / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def tiny_model():
    from denoiser.demucs import Demucs
    return Demucs(hidden=4, depth=2, resample=1)


@pytest.fixture
def tiny(tmp_path):
    make_split(tmp_path, "train", 4)
    make_split(tmp_path, "val", 2)
    cfg = yaml.safe_load(open(ROOT / "configs" / "data.yaml"))
    cfg["train"].update(crop_s=0.5, batch_size=2, val_wer_every=2, val_wer_n=2,
                        checkpoints=str(tmp_path / "ckpt"), log=str(tmp_path / "log.csv"))
    return tmp_path, cfg


def run(tiny, epochs):
    tmp, cfg = tiny
    fake_asr = lambda items: ["hello world"] * len(items)
    return td.train(cfg, tmp / "data", max_epochs=epochs, model_fn=tiny_model, asr=fake_asr, device="cpu")


def test_train_logs_checkpoints_and_resumes(tiny):
    tmp, cfg = tiny
    run(tiny, 1)
    log = list(csv.DictReader(open(tmp / "log.csv")))
    # epoch 0 = the initial (zero-shot) model: the reference for the "val WER worse than
    # demucs_zeroshot" fallback rule; no training loss yet.
    assert [r["epoch"] for r in log] == ["0", "1"]
    assert log[0]["train_loss"] == "" and float(log[0]["val_wer"]) == 0.0 and float(log[0]["val_loss"]) > 0
    assert {"epoch", "train_loss", "val_loss", "val_wer", "lr", "seconds"} <= set(log[1])
    assert log[1]["val_wer"] == ""                       # WER only every val_wer_every epochs
    assert (tmp / "ckpt" / "latest.pt").exists() and (tmp / "ckpt" / "best.pt").exists()
    first = torch.load(tmp / "ckpt" / "latest.pt", weights_only=False)
    run(tiny, 2)                                          # resumes at epoch 2, not from scratch
    log = list(csv.DictReader(open(tmp / "log.csv")))
    assert [r["epoch"] for r in log] == ["0", "1", "2"]   # no second epoch-0 row on resume
    assert float(log[2]["val_wer"]) == 0.0
    second = torch.load(tmp / "ckpt" / "latest.pt", weights_only=False)
    assert second["epoch"] == 2 and first["epoch"] == 1
    # best_wer.pt: lowest val WER among trained epochs (epoch 0 is only the reference)
    assert torch.load(tmp / "ckpt" / "best_wer.pt", weights_only=False)["epoch"] == 2
    assert [r["val_wer_n"] for r in log] == ["2", "", "2"]   # utterances behind each WER check
    assert any(not torch.equal(first["model"][k], second["model"][k]) for k in first["model"])


def test_val_crops_are_fixed_across_epochs(tiny):
    tmp, cfg = tiny
    a = td.val_batches(cfg, tmp / "data")
    b = td.val_batches(cfg, tmp / "data")
    assert all(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(a, b))


def test_plot_curves_handles_epoch_0_row(tmp_path):
    log = tmp_path / "log.csv"
    with open(log, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=td.LOG_FIELDS)
        w.writeheader()
        w.writerow(dict.fromkeys(td.LOG_FIELDS, "") | {"epoch": 0, "val_loss": 6.7, "val_wer": 0.4})
        for e in (1, 2):
            w.writerow(dict.fromkeys(td.LOG_FIELDS, "") | {"epoch": e, "train_loss": 6.5, "val_loss": 6.6,
                                                           "val_wer": 0.38 if e == 2 else ""})
    td.plot_curves(log, tmp_path / "c.png")
    assert (tmp_path / "c.png").stat().st_size > 5000


def test_best_wer_restarts_when_the_wer_subset_changes(tiny):
    # WERs on different val subsets are not comparable: after switching val_wer_n, the first check
    # on the new subset must become best_wer.pt even if its WER is numerically higher.
    tmp, cfg = tiny
    cfg["train"]["val_wer_n"] = 1
    run(tiny, 2)                                            # WER 0.0 on 1 utterance at epoch 2
    cfg["train"]["val_wer_n"] = 2
    bad = lambda items: ["completely wrong words"] * len(items)
    td.train(cfg, tmp / "data", max_epochs=4, model_fn=tiny_model, asr=bad, device="cpu")
    best = torch.load(tmp / "ckpt" / "best_wer.pt", weights_only=False)
    assert best["epoch"] == 4 and best["best_wer_n"] == 2
    log = list(csv.DictReader(open(tmp / "log.csv")))
    assert [r["val_wer_n"] for r in log if r["val_wer"] != ""] == ["1", "1", "2"]


def test_level_tied_output_has_the_input_rms():
    # Run 1 diverged: the RMS-normalized loss ignores level, so the output level drifted (+99 dB by
    # epoch 35) and broke Whisper. LevelTied scales each output to its input's RMS.
    lt = td.LevelTied(tiny_model())
    x = 0.03 * torch.randn(3, 1, 8000)
    y = lt(x)
    rms = lambda v: v.pow(2).mean(-1).sqrt()
    torch.testing.assert_close(rms(y), rms(x), rtol=1e-4, atol=1e-7)
    assert y.shape == x.shape


def test_level_tied_keeps_the_loss_value_and_gradients():
    # The loss is scale-invariant, so tying the level changes nothing it measures.
    lt = td.LevelTied(tiny_model())
    x, ref = 0.03 * torch.randn(2, 1, 8000), torch.randn(2, 8000)
    a = td.mrstft_loss(lt(x)[:, 0], ref, CFG["train"])
    b = td.mrstft_loss(lt.inner(x)[:, 0], ref, CFG["train"])
    assert a.item() == pytest.approx(b.item(), rel=1e-4)
    a.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in lt.inner.parameters())


def test_checkpoints_hold_plain_demucs_weights(tiny):
    # baselines.py loads checkpoints into a plain dns64; the wrapper must not prefix the keys.
    tmp, cfg = tiny
    run(tiny, 1)
    st = torch.load(tmp / "ckpt" / "latest.pt", weights_only=False)
    tiny_model().load_state_dict(st["model"])               # strict: raises on "inner." prefixes


def test_wer_title_states_the_logged_subset_size():
    # Catches: a hard-coded "50-utterance" title when val_wer_n was 200.
    rows = [{"val_wer": "", "val_wer_n": ""}, {"val_wer": "0.4", "val_wer_n": "200"}]
    assert "200 val utterances" in td.wer_title(rows)
    assert "50" not in td.wer_title(rows)


def test_plot_curves_draws_reference_lines(tmp_path):
    log = tmp_path / "log.csv"
    with open(log, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=td.LOG_FIELDS)
        w.writeheader()
        for e in (0, 1, 2):
            w.writerow(dict.fromkeys(td.LOG_FIELDS, "") | {"epoch": e, "train_loss": "" if e == 0 else 6.5,
                                                           "val_loss": 6.6, "val_wer": 0.4, "val_wer_n": 200})
    td.plot_curves(log, tmp_path / "c.png", references={"raw (no enhancement)": 0.36})
    assert (tmp_path / "c.png").stat().st_size > 5000


# --- P1a: ASR-aware loss section, fp16 GradScaler, float32 level tie ------------------------

def test_section_config_merges_over_train_without_touching_the_original():
    cfg = {"train": {"lr": 1e-4, "batch_size": 16}, "train_asr": {"lr": 1e-5, "asr_lambda": 0.1}}
    out = td.section_config(cfg, "train_asr")
    assert out["train"] == {"lr": 1e-5, "batch_size": 16, "asr_lambda": 0.1}
    assert cfg["train"] == {"lr": 1e-4, "batch_size": 16}
    assert td.section_config(cfg, "train") is cfg


def test_config_has_a_train_asr_section_with_float16_and_own_outputs():
    s = CFG["train_asr"]
    assert s["amp_dtype"] == "float16" and s["lr"] == 1e-5 and s["asr_lambda"] > 0
    assert s["checkpoints"] != CFG["train"]["checkpoints"] and s["log"] != CFG["train"]["log"]


def test_loss_terms_adds_lambda_weighted_stft_to_asr():
    tc = dict(CFG["train"], asr_lambda=0.5)
    est, ref = torch.randn(2, FS), torch.randn(2, FS)
    asr = lambda e, r: (e - r).pow(2).mean()
    total, a, s = td.loss_terms(est, ref, tc, asr)
    assert a.item() == pytest.approx(asr(est, ref).item())
    assert s.item() == pytest.approx(td.mrstft_loss(est, ref, tc).item())
    assert total.item() == pytest.approx(a.item() + 0.5 * s.item(), rel=1e-6)
    total0, a0, _ = td.loss_terms(est, ref, CFG["train"], None)       # no asr_lambda: STFT only
    assert a0 is None and total0.item() == pytest.approx(td.mrstft_loss(est, ref, CFG["train"]).item())


def test_loss_terms_is_float32_under_autocast():
    est, ref = torch.randn(2, FS).bfloat16(), torch.randn(2, FS)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        total, _, _ = td.loss_terms(est, ref, dict(CFG["train"], asr_lambda=1.0), lambda e, r: (e.float() - r).pow(2).mean())
    assert total.dtype == torch.float32


def test_scaler_step_reports_a_skipped_overflow_and_keeps_weights():
    p = torch.nn.Parameter(torch.ones(3))
    opt = torch.optim.Adam([p], lr=0.1)
    scaler = torch.amp.GradScaler("cpu", init_scale=4.0)
    assert td.scaler_step(scaler, opt, (p * float("inf")).sum()) is True
    assert torch.equal(p.detach(), torch.ones(3))
    assert td.scaler_step(scaler, opt, (p * 2).sum()) is False
    assert not torch.equal(p.detach(), torch.ones(3))


class _HalfOut(torch.nn.Module):
    """Stands in for Demucs under CUDA fp16 autocast: returns a low-precision, very quiet output."""
    def forward(self, x):
        return (x * 1e-4).to(torch.float16)


def test_level_tied_rescales_in_float32():
    # Catches: the gain rms(x)/rms(y) applied in float16 (here 1e4: fine) and the result left in
    # float16, so the losses downstream would see half-precision audio.
    y = td.LevelTied(_HalfOut())(0.03 * torch.randn(2, 1, 8000))
    assert y.dtype == torch.float32


def test_train_with_asr_section_logs_components_and_resumes(tiny):
    tmp, cfg = tiny
    cfg["train"].update(asr_lambda=0.1)
    fake = lambda items: ["hello world"] * len(items)
    asr_loss = lambda e, r: (e - r).pow(2).mean()
    kw = dict(model_fn=tiny_model, asr=fake, device="cpu", asr_loss=asr_loss)
    td.train(cfg, tmp / "data", max_epochs=1, **kw)
    td.train(cfg, tmp / "data", max_epochs=2, **kw)
    log = list(csv.DictReader(open(tmp / "log.csv")))
    assert [r["epoch"] for r in log] == ["0", "1", "2"]
    for r in log[1:]:
        assert float(r["train_asr"]) > 0 and float(r["train_stft"]) > 0 and r["amp_skips"] == "0"
        assert float(r["val_loss"]) == pytest.approx(float(r["val_asr"]) + 0.1 * float(r["val_stft"]), rel=1e-4)


def test_train_subset_uses_n_utterances(tiny):
    tmp, cfg = tiny
    td.train(cfg, tmp / "data", max_epochs=1, model_fn=tiny_model, asr=lambda its: ["hello world"] * len(its),
             device="cpu", train_subset=2)
    assert list(csv.DictReader(open(tmp / "log.csv")))[1]["n_train"] == "2"


# --- P1b: noise-gap FiLM ---------------------------------------------------------------------

def tiny_film():
    from src.film import FiLMDemucs
    return FiLMDemucs(tiny_model(), emb_dim=8)


def film_run(tiny, epochs):
    tmp, cfg = tiny
    cfg["train"].update(asr_lambda=0.1, film=True, film_lr=1e-3, lr=1e-4)
    return td.train(cfg, tmp / "data", max_epochs=epochs, model_fn=tiny_film, device="cpu",
                    asr=lambda its: ["hello world"] * len(its), asr_loss=lambda e, r: (e - r).pow(2).mean())


def test_load_gaps_returns_hydrophone_gap_per_id(tiny):
    tmp, cfg = tiny
    g = td.load_gaps(cfg, tmp / "data", "val")
    assert sorted(g) == ["val0", "val1"] and g["val0"].shape == (3040,) and g["val0"].dtype == np.int16


def test_train_with_film_logs_film_dev_and_resumes(tiny):
    tmp, _ = tiny
    film_run(tiny, 1)
    film_run(tiny, 2)
    log = list(csv.DictReader(open(tmp / "log.csv")))
    assert [r["epoch"] for r in log] == ["0", "1", "2"]
    assert float(log[0]["film_dev"]) == pytest.approx(0.0, abs=1e-7)
    assert float(log[2]["film_dev"]) > 0
    from src.film import FiLMDemucs
    tiny_film().load_state_dict(torch.load(tmp / "ckpt" / "latest.pt", weights_only=False)["model"])


def test_film_optimizer_has_two_lr_groups(tiny):
    tmp, _ = tiny
    film_run(tiny, 1)
    groups = torch.load(tmp / "ckpt" / "latest.pt", weights_only=False)["opt"]["param_groups"]
    assert [g["lr"] for g in groups] == [1e-4, 1e-3]
    n_new = sum(p.numel() for p in tiny_film().new_parameters())
    assert len(groups[1]["params"]) == len(tiny_film().new_parameters()) and n_new > 0


def test_config_has_train_film_noise_section_inheriting_train_asr():
    cfg = yaml.safe_load(open(ROOT / "configs" / "data.yaml"))
    f, a = cfg["train_film_noise"], cfg["train_asr"]
    for k in ("asr_lambda", "lr", "amp_dtype", "batch_size"):
        assert f[k] == a[k]
    assert f["film"] is True and f["film_lr"] == 1e-4 and f["emb_dim"] == 64
    assert f["checkpoints"] == "checkpoints/demucs_film_noise" and f["log"] != a["log"]
