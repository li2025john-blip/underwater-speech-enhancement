"""P2a LoRA wrapper: fresh/disabled adapters are the base model; kv-cache decoding; adapter round trip."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.lora import LoRALinear, adapter_state, apply_lora, load_adapter, lora_modules, set_lora_enabled  # noqa: E402

LC = {"r": 4, "alpha": 8, "dropout": 0.0, "parts": ["encoder", "decoder"],
      "attn_targets": ["query", "key", "value", "out"], "mlp": True}


def test_lora_linear_zero_b_is_identity_and_disabled_is_base():
    base = torch.nn.Linear(6, 5)
    m = LoRALinear(base, 2, 4, 0.0)
    x = torch.randn(3, 6)
    assert torch.equal(m(x), base(x))
    with torch.no_grad():
        m.lora_B.normal_()
    assert not torch.allclose(m(x), base(x))
    m.enabled = False
    assert torch.equal(m(x), base(x))


@pytest.fixture(scope="module")
def tiny():
    whisper = pytest.importorskip("whisper")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return whisper, whisper.load_model("small.en", device=dev), dev


def test_apply_lora_targets_and_freezing(tiny):
    whisper, model, dev = tiny
    m = whisper.load_model("small.en", device=dev)
    params = apply_lora(m, LC)
    n_blocks = len(m.encoder.blocks) + len(m.decoder.blocks)
    # encoder: 4 attn + 2 mlp per block; decoder: 8 attn (self + cross) + 2 mlp
    assert len(lora_modules(m)) == 6 * len(m.encoder.blocks) + 10 * len(m.decoder.blocks)
    assert all(p.requires_grad for p in params)
    assert sum(p.requires_grad for p in m.parameters()) == len(params) and n_blocks > 0
    with pytest.raises(ValueError):
        apply_lora(m, LC)


def test_trained_adapter_changes_output_disabled_restores_base_and_round_trips(tiny, tmp_path):
    whisper, base, dev = tiny
    m = whisper.load_model("small.en", device=dev)
    apply_lora(m, LC)
    mel = torch.randn(1, 80, 3000, device=dev)
    tokens = torch.tensor([[50257, 50363]], device=dev)
    with torch.no_grad():
        ref = base(mel, tokens)
        assert torch.equal(m(mel, tokens), ref)              # fresh adapter: B = 0
        for mod in lora_modules(m):
            mod.lora_B.normal_(std=0.01)
        trained = m(mel, tokens)
        assert not torch.allclose(trained, ref)
        set_lora_enabled(m, False)
        assert torch.equal(m(mel, tokens), ref)              # disabled: exactly the base model
        set_lora_enabled(m, True)
    torch.save({"adapter": adapter_state(m), "lora_config": LC}, tmp_path / "a.pt")
    m2 = whisper.load_model("small.en", device=dev)
    load_adapter(m2, tmp_path / "a.pt")
    with torch.no_grad():
        assert torch.allclose(m2(mel, tokens), trained)


def test_kv_cache_decoding_works_with_wrapped_key_value(tiny):
    import numpy as np
    whisper, base, dev = tiny
    m = whisper.load_model("small.en", device=dev)
    apply_lora(m, LC)
    audio = np.zeros(16000 * 2, dtype=np.float32)
    a = base.transcribe(audio, temperature=0.0, language="en", condition_on_previous_text=False, fp16=dev == "cuda")
    b = m.transcribe(audio, temperature=0.0, language="en", condition_on_previous_text=False, fp16=dev == "cuda")
    assert a["text"] == b["text"]
