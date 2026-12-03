"""P1a ASR-aware loss: differentiable log-mel, trimmed-position Whisper encoder, feature loss."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
whisper = pytest.importorskip("whisper")
from src import asr_loss as al  # noqa: E402

FS = 16000
DEV = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def wmodel():
    return whisper.load_model("small.en", device=DEV)


def _speechlike(n, seed=0, scale=0.03):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(n) / FS
    x = sum(torch.sin(2 * torch.pi * f * t + torch.rand(1, generator=g) * 6) for f in (220, 640, 1300, 2500))
    return scale * x * (1 + 0.5 * torch.sin(2 * torch.pi * 3 * t)) + 1e-3 * torch.randn(n, generator=g)


def test_log_mel_matches_whisper_per_item_in_a_mixed_level_batch():
    # A loud and a quiet item in one batch: whisper's max-8 clamp is global over the tensor, ours
    # must be per item, so each row equals whisper's output on that item alone.
    loud, quiet = _speechlike(4 * FS, 0, 0.3), _speechlike(4 * FS, 1, 0.001)
    ours = al.log_mel(torch.stack([loud, quiet]))
    assert ours.shape == (2, 80, 400)
    for i, a in enumerate((loud, quiet)):
        ref = whisper.log_mel_spectrogram(a)
        torch.testing.assert_close(ours[i], ref, atol=1e-4, rtol=0)


def test_log_mel_of_silence_is_finite():
    assert torch.isfinite(al.log_mel(torch.zeros(1, 4 * FS))).all()


def test_trimmed_encoder_equals_standard_encoder_at_full_length(wmodel):
    mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(_speechlike(5 * FS))).to(DEV)[None]
    with torch.no_grad():
        ref = wmodel.encoder(mel)
        ours = al.encode_trimmed(wmodel.encoder, mel)
    assert ours.shape == ref.shape == (1, 1500, 768)
    torch.testing.assert_close(ours, ref, atol=1e-4, rtol=1e-4)


def test_trimmed_encoder_handles_a_4s_crop(wmodel):
    with torch.no_grad():
        z = al.encode_trimmed(wmodel.encoder, al.log_mel(_speechlike(4 * FS)[None]).to(DEV))
    assert z.shape == (1, 200, 768) and torch.isfinite(z).all()


def test_feature_loss_zero_for_identical_and_positive_otherwise(wmodel):
    loss = al.WhisperFeatureLoss(wmodel, target_rms=0.0316)
    x = _speechlike(4 * FS)[None].to(DEV)
    assert loss(x, x).item() == pytest.approx(0.0, abs=1e-6)
    assert loss(_speechlike(4 * FS, seed=5)[None].to(DEV) * 0 + torch.randn_like(x) * 0.03, x).item() > 0.01


def test_feature_loss_is_level_invariant(wmodel):
    loss = al.WhisperFeatureLoss(wmodel, target_rms=0.0316)
    x, y = _speechlike(4 * FS, 0)[None].to(DEV), _speechlike(4 * FS, 3)[None].to(DEV)
    assert loss(3.0 * y, x).item() == pytest.approx(loss(y, x).item(), rel=1e-3)


def test_feature_loss_grad_reaches_input_but_not_whisper(wmodel):
    loss = al.WhisperFeatureLoss(wmodel, target_rms=0.0316)
    est = (_speechlike(4 * FS, 2)[None].to(DEV)).requires_grad_(True)
    loss(est, _speechlike(4 * FS, 0)[None].to(DEV)).backward()
    assert est.grad is not None and torch.isfinite(est.grad).all() and est.grad.abs().sum() > 0
    assert all(not p.requires_grad and p.grad is None for p in wmodel.parameters())
    assert not wmodel.training


def test_feature_gap_is_zero_for_a_full_30s_crop_and_small_but_nonzero_for_4s(wmodel):
    sys.path.insert(0, str(ROOT / "scripts"))
    import asr_feature_gap as g
    full = g.feature_gap(wmodel, _speechlike(30 * FS))
    assert full["rel_l2"] < 1e-4 and full["cos"] > 0.9999
    short = g.feature_gap(wmodel, _speechlike(4 * FS))
    assert 0 < short["rel_l2"] < 2 and set(short) >= {"rel_l2", "cos", "tokens"} and short["tokens"] == 200
