"""whisper_lora_array_2k front end: per-frame Transformer across hydrophones, residual on h0's log-mel."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import array_frontend as af  # noqa: E402

whisper = pytest.importorskip("whisper")


def _fe(**k):
    torch.manual_seed(0)
    return af.ArrayFrontEnd(**k).eval()


def _perturb_out(fe):
    with torch.no_grad():
        fe.out_proj.weight.normal_(0, 0.1)
        fe.out_proj.bias.normal_(0, 0.1)


def test_init_is_exact_identity():
    m = torch.randn(2, 4, 80, 50)
    assert torch.equal(_fe()(m), m[:, 0])


def test_param_count_about_110k():
    n = sum(p.numel() for p in _fe().parameters())
    print("front-end parameters:", n)
    assert 90_000 < n < 130_000


def test_attention_only_across_hydrophones():
    fe = _fe()
    _perturb_out(fe)
    m = torch.randn(1, 4, 80, 20)
    m2 = m.clone()
    m2[0, 2, :, 7] += 1.0
    with torch.no_grad():
        d = (fe(m2) - fe(m)).abs().amax(dim=1)[0]          # per frame
    assert d[7] > 1e-4 and torch.all(d[torch.arange(20) != 7] == 0)


def test_record_attention_shape_and_rows_sum_to_1():
    fe = _fe(layers=2, heads=2)
    with torch.no_grad():
        fe(torch.randn(3, 4, 80, 11), record=True)
    assert len(fe.last_attn) == 2
    for a in fe.last_attn:
        assert a.shape == (3 * 11, 2, 4, 4)
        torch.testing.assert_close(a.sum(-1), torch.ones(3 * 11, 2, 4))


def test_any_frame_count():
    fe = _fe()
    _perturb_out(fe)
    with torch.no_grad():
        assert fe(torch.randn(1, 4, 80, 3500)).shape == (1, 80, 3500)


def test_multichannel_mel_channel0_equals_whisper():
    x = (np.random.default_rng(0).standard_normal((4, 16000)) * 0.05).astype(np.float32)
    x[1] *= 10                                               # separate per-channel normalization
    mel = af.multichannel_log_mel(x, padding=480000)
    assert mel.shape[:2] == (4, 80)
    for c in range(4):
        assert torch.equal(mel[c], whisper.log_mel_spectrogram(torch.from_numpy(x[c]), padding=480000))


def test_patch_restores_on_exception():
    mod = sys.modules["whisper.transcribe"]
    orig = mod.log_mel_spectrogram
    with pytest.raises(RuntimeError):
        with af.array_transcribe_mel(_fe()):
            assert mod.log_mel_spectrogram is not orig
            raise RuntimeError("boom")
    assert mod.log_mel_spectrogram is orig


def test_patched_mel_rejects_mono():
    with af.array_transcribe_mel(_fe()):
        f = sys.modules["whisper.transcribe"].log_mel_spectrogram
        with pytest.raises(ValueError):
            f(np.zeros(16000, np.float32), 80, padding=480000)


def test_patched_mel_at_init_equals_h0_mel():
    x = (np.random.default_rng(1).standard_normal((4, 8000)) * 0.05).astype(np.float32)
    with af.array_transcribe_mel(_fe()):
        out = sys.modules["whisper.transcribe"].log_mel_spectrogram(x, 80, padding=480000)
    assert torch.equal(out.cpu(), whisper.log_mel_spectrogram(torch.from_numpy(x[0]), padding=480000))


def test_gradients_reach_all_params():
    fe = af.ArrayFrontEnd().train()
    fe(torch.randn(2, 4, 80, 9)).pow(2).sum().backward()
    for name, p in fe.named_parameters():
        assert p.grad is not None, name
    assert fe.out_proj.weight.grad.abs().sum() > 0


def test_save_load_roundtrip():
    fe = _fe(layers=1)
    _perturb_out(fe)
    fe2 = af.load_frontend(af.save_state(fe), "cpu")
    m = torch.randn(1, 4, 80, 5)
    with torch.no_grad():
        assert torch.equal(fe(m), fe2(m)) and len(fe2.layers) == 1


def test_residual_masked_beyond_content_frames():
    # training sees 3000 frames (mostly padding); transcribe only feeds content frames, so the
    # residual must be zero beyond each utterance's content (same input gap as the mono control)
    fe = _fe()
    _perturb_out(fe)
    m = torch.randn(2, 4, 80, 10)
    with torch.no_grad():
        y = fe(m, n_frames=torch.tensor([5, 8]))
    assert torch.equal(y[0, :, 5:], m[0, 0, :, 5:]) and torch.equal(y[1, :, 8:], m[1, 0, :, 8:])
    assert not torch.equal(y[0, :, :5], m[0, 0, :, :5]) and not torch.equal(y[1, :, :8], m[1, 0, :, :8])


def test_patched_mel_masks_transcribe_padding():
    fe = _fe()
    _perturb_out(fe)
    x = (np.random.default_rng(2).standard_normal((4, 8000)) * 0.05).astype(np.float32)
    with af.array_transcribe_mel(fe):
        out = sys.modules["whisper.transcribe"].log_mel_spectrogram(x, 80, padding=480000).cpu()
    h0 = whisper.log_mel_spectrogram(torch.from_numpy(x[0]), padding=480000)
    assert out.shape == h0.shape and torch.equal(out[:, 8000 // 160:], h0[:, 8000 // 160:])


# --- whisper_lora_array_dasanchor_2k: residual base = a chosen input (the delay-and-sum token) ----

def test_anchor_init_is_exact_identity_on_anchor():
    m = torch.randn(2, 5, 80, 30)
    fe = _fe(n_ch=5, anchor=4)
    assert torch.equal(fe(m), m[:, 4]) and fe.config["anchor"] == 4


def test_anchor_mask_keeps_anchor_beyond_content():
    fe = _fe(n_ch=5, anchor=4)
    _perturb_out(fe)
    m = torch.randn(1, 5, 80, 10)
    with torch.no_grad():
        y = fe(m, n_frames=[6])
    assert torch.equal(y[0, :, 6:], m[0, 4, :, 6:]) and not torch.equal(y[0, :, :6], m[0, 4, :, :6])


def test_anchor_out_of_range_raises():
    with pytest.raises(ValueError):
        af.ArrayFrontEnd(n_ch=4, anchor=4)


def test_default_anchor_zero_and_old_state_loads():
    fe = _fe()
    assert fe.config["anchor"] == 0
    d = af.save_state(fe)
    del d["config"]["anchor"]                       # checkpoints saved before the option existed
    assert af.load_frontend(d, "cpu").anchor == 0


def test_patched_mel_at_init_equals_anchor_mel():
    x = (np.random.default_rng(3).standard_normal((5, 8000)) * 0.05).astype(np.float32)
    with af.array_transcribe_mel(_fe(n_ch=5, anchor=4)):
        out = sys.modules["whisper.transcribe"].log_mel_spectrogram(x, 80, padding=480000)
    assert torch.equal(out.cpu(), whisper.log_mel_spectrogram(torch.from_numpy(x[4]), padding=480000))
