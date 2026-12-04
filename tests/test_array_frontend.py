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


# --- whisper_lora_array_v2_2k: shared normalization, temporal context, gated selection ------------

def _x5(seed=4, n=8000):
    x = (np.random.default_rng(seed).standard_normal((5, n)) * 0.05).astype(np.float32)
    x[1] *= 10                                          # a louder source
    return x


def test_shared_norm_anchor_equals_whisper_exactly():
    x = _x5()
    mel = af.multichannel_log_mel(x, padding=480000, shared_anchor=4)
    assert torch.equal(mel[4], whisper.log_mel_spectrogram(torch.from_numpy(x[4]), padding=480000))


def test_shared_norm_preserves_relative_level():
    # Whisper's log-mel is absolute log10 power; the only per-utterance step is the floor at max - 8.
    # Shared normalization = the anchor's floor for every source (a much quieter source is floored at the
    # anchor's floor, not at its own max - 8, so it no longer looks as loud as the anchor near its own floor).
    x = _x5()
    x[2] = 10 * x[4]                                    # +20 dB -> +2 in log10 power -> +0.5 after (x + 4) / 4
    x[3] = 1e-3 * x[4]                                  # -60 dB -> -6 in log10 power -> -1.5
    mel = af.multichannel_log_mel(x, shared_anchor=4)
    floor = mel[4].max() - 2.0                          # the anchor's floor (max - 8) / 4 in scaled units
    keep = mel[4] > floor + 0.6                         # bins where neither source 2 nor 3 hits the floor... for 2
    torch.testing.assert_close(mel[2][keep], mel[4][keep] + 0.5, atol=1e-4, rtol=0)
    assert torch.isclose(mel[3].min(), floor, atol=1e-6)                      # floored at the anchor's floor
    sep = af.multichannel_log_mel(x)
    assert sep[3].min() < mel[3].min() - 0.1                                   # its own (lower) floor
    torch.testing.assert_close(sep[4], mel[4])


def _v2(**k):
    torch.manual_seed(0)
    return af.ArrayFrontEndV2(**{"n_ch": 5, "anchor": 4, **k}).eval()


def _open_v2(fe):
    with torch.no_grad():
        fe.gate.fill_(0.7)
        fe.sel.weight.normal_(0, 0.5)


def test_v2_init_is_exact_identity_on_anchor_with_uniform_selection():
    m = torch.randn(2, 5, 80, 30)
    fe = _v2()
    assert torch.equal(fe(m, record=True), m[:, 4])
    torch.testing.assert_close(fe.last_weights, torch.full((2, 30, 5), 0.2))
    assert fe.config["kind"] == "v2" and fe.config["shared_norm"] is True and float(fe.gate) == 0.0


def test_v2_gate_gets_gradient_at_init():
    fe = af.ArrayFrontEndV2(n_ch=5, anchor=4).train()
    fe(torch.randn(2, 5, 80, 9)).pow(2).sum().backward()
    assert fe.gate.grad is not None and fe.gate.grad.abs() > 0


def test_v2_output_is_gated_weighted_sum():
    fe = _v2()
    _open_v2(fe)
    m = torch.randn(1, 5, 80, 12)
    with torch.no_grad():
        y = fe(m, record=True)
        sel = (fe.last_weights[0].T[:, None, :] * m[0]).sum(0)          # (80, F)
    torch.testing.assert_close(y[0], m[0, 4] + 0.7 * (sel - m[0, 4]))
    torch.testing.assert_close(fe.last_weights.sum(-1), torch.ones(1, 12))


def test_v2_temporal_context_is_local():
    fe = _v2(context=5)
    _open_v2(fe)
    m = torch.randn(1, 5, 80, 20)
    m2 = m.clone()
    m2[0, 2, :, 7] += 1.0
    with torch.no_grad():
        d = (fe(m2) - fe(m)).abs().amax(dim=1)[0]
    assert torch.all(d[2:13] > 0) and torch.all(d[:2] == 0) and torch.all(d[13:] == 0)


def test_v2_masked_beyond_content():
    fe = _v2()
    _open_v2(fe)
    m = torch.randn(1, 5, 80, 10)
    with torch.no_grad():
        y = fe(m, n_frames=[6])
    assert torch.equal(y[0, :, 6:], m[0, 4, :, 6:]) and not torch.equal(y[0, :, :6], m[0, 4, :, :6])


def test_v2_save_load_roundtrip_dispatches_kind():
    fe = _v2()
    _open_v2(fe)
    fe2 = af.load_frontend(af.save_state(fe), "cpu")
    m = torch.randn(1, 5, 80, 8)
    with torch.no_grad():
        assert isinstance(fe2, af.ArrayFrontEndV2) and torch.equal(fe(m), fe2(m))


def test_v2_patched_mel_uses_shared_norm_and_init_equals_anchor():
    x = _x5()
    fe = _v2()
    with af.array_transcribe_mel(fe):
        out = sys.modules["whisper.transcribe"].log_mel_spectrogram(x, 80, padding=480000)
    assert torch.equal(out.cpu(), whisper.log_mel_spectrogram(torch.from_numpy(x[4]), padding=480000))
    _open_v2(fe)
    with af.array_transcribe_mel(fe):
        out = sys.modules["whisper.transcribe"].log_mel_spectrogram(x, 80, padding=480000).cpu()
    mels = af.multichannel_log_mel(x, padding=480000, shared_anchor=4)
    with torch.no_grad():
        ref = fe(mels[None], n_frames=[8000 // 160])[0]
    assert torch.equal(out, ref)
