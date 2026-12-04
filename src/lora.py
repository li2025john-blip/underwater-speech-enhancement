"""P2a: LoRA adapters for the openai-whisper model the evaluator uses (no peft dependency).

Each targeted Linear W becomes y = W x + (alpha / r) * B A dropout(x), with A (r x in) Kaiming-
initialized and B (out x r) zero, so a fresh adapter is exactly the base model. The base weights
stay frozen. With the adapter disabled (set_lora_enabled(model, False)) forward is literally the
base Linear, so the adapter-off pipeline is the evaluator's raw recognizer, bit for bit.

Targets are attribute names inside whisper.model.MultiHeadAttention ("query", "key", "value",
"out") and the MLP ("mlp.0", "mlp.2" = fc1, fc2), in the encoder and/or decoder (self- and
cross-attention). Whisper's kv-cache hooks attach to `attn.key` / `attn.value`, i.e. to the
wrapper, so cached decoding works unchanged.

Usage (scoring):  model = whisper.load_model("small.en"); load_adapter(model, "best_wer.pt")
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base, self.r, self.scale = base, int(r), float(alpha) / float(r)
        self.lora_A = nn.Parameter(torch.empty(self.r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        a, b = self.lora_A.to(x.dtype), self.lora_B.to(x.dtype)
        return y + F.linear(F.linear(self.drop(x), a), b) * self.scale


def _targets(model, lcfg):
    """[(parent module, attribute name, qualified name)] of the Linears to wrap."""
    from whisper.model import MultiHeadAttention, ResidualAttentionBlock

    out = []
    for part in lcfg["parts"]:                         # "encoder", "decoder"
        for bname, block in getattr(model, part).named_modules():
            if isinstance(block, MultiHeadAttention):
                out += [(block, t, f"{part}.{bname}.{t}") for t in lcfg["attn_targets"]]
            elif isinstance(block, ResidualAttentionBlock) and lcfg.get("mlp", False):
                out += [(block.mlp, i, f"{part}.{bname}.mlp.{i}") for i in ("0", "2")]
    return out


def apply_lora(model, lcfg):
    """Freeze every base parameter and wrap the target Linears. Returns the LoRA parameter list."""
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for parent, attr, _ in _targets(model, lcfg):
        base = parent._modules[attr]
        if isinstance(base, LoRALinear):
            raise ValueError("LoRA already applied")
        w = LoRALinear(base, lcfg["r"], lcfg["alpha"], lcfg["dropout"]).to(base.weight.device)
        parent._modules[attr] = w
        params += [w.lora_A, w.lora_B]
    return params


def lora_modules(model):
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def set_lora_enabled(model, enabled):
    for m in lora_modules(model):
        m.enabled = bool(enabled)


def adapter_state(model):
    """Only the LoRA tensors (names as in model.state_dict())."""
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if ".lora_A" in k or ".lora_B" in k}


def load_adapter(model, path, device=None, allow_frontend=False):
    """Apply LoRA with the checkpoint's own config and load its adapter weights (strict on LoRA keys).

    A checkpoint with an array front end (whisper_lora_array_2k) is refused unless allow_frontend:
    loading only its adapter would silently score the model without its front end (mono input)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "frontend" in ck and not allow_frontend:
        raise ValueError(f"{path} has an array front end: load it with src.array_frontend.load_frontend and "
                         "transcribe 4-channel audio inside array_transcribe_mel (pass allow_frontend=True)")
    apply_lora(model, ck["lora_config"])
    state = ck["adapter"]
    missing = set(adapter_state(model)) - set(state)
    extra = set(state) - set(adapter_state(model))
    if missing or extra:
        raise ValueError(f"adapter keys: missing {sorted(missing)[:3]}, unexpected {sorted(extra)[:3]}")
    model.load_state_dict(state, strict=False)
    if device is not None:
        model.to(device)
    model.eval()
    return ck
