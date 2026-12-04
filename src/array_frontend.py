"""whisper_lora_array_2k: array-aware front end for Whisper (4 hydrophones -> one log-mel).

Per time frame, each hydrophone's 80-bin log-mel becomes a token (Linear 80 -> d plus a learned
hydrophone embedding); pre-LN Transformer layers attend across the M hydrophone tokens of that
frame only (never across time: Whisper's encoder models time). The M outputs are mean-pooled,
projected back to 80 bins by a zero-initialized Linear, and added to hydrophone 0's log-mel. At
initialization the output is therefore exactly hydrophone 0's log-mel (x + 0.0 == x).

Each hydrophone's log-mel is Whisper's own `log_mel_spectrogram`, computed separately (own
max - 8 clamp and (x + 4) / 4 scaling), so hydrophone 0's channel is bit-identical to the raw path.

Inference through the evaluator's own call (`model.transcribe`):

    with array_transcribe_mel(frontend):
        model.transcribe(rx.T, ...)          # rx.T: (4, T) float32, all hydrophones of _rx.flac

`array_transcribe_mel` replaces `log_mel_spectrogram` inside `whisper.transcribe` (the only place
transcribe reads its audio). The front end is frame-local, so it works on transcribe's full
padded mel; decoding is unchanged.
"""
import contextlib
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class _Attention(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                      # x: (N, M, d) -> (N, M, d), probs (N, h, M, M)
        n, m, d = x.shape
        q, k, v = self.qkv(x).view(n, m, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        p = torch.softmax(q @ k.transpose(-1, -2) / (d // self.h) ** 0.5, dim=-1)
        y = (self.drop(p) @ v).transpose(1, 2).reshape(n, m, d)
        return self.out(y), p


class _Layer(nn.Module):
    def __init__(self, d, heads, ff, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = _Attention(d, heads, dropout)
        self.mlp = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        a, p = self.attn(self.ln1(x))
        x = x + self.drop(a)
        return x + self.drop(self.mlp(self.ln2(x))), p


class ArrayFrontEnd(nn.Module):
    def __init__(self, n_mels=80, n_ch=4, d=64, layers=2, heads=2, ff=256, dropout=0.1, anchor=0):
        """anchor: the input whose log-mel the residual is added to (0 = hydrophone 0; in
        whisper_lora_array_dasanchor_2k, n_ch - 1 = the delay-and-sum token)."""
        super().__init__()
        if not 0 <= anchor < n_ch:
            raise ValueError(f"anchor {anchor} outside 0..{n_ch - 1}")
        self.config = dict(n_mels=n_mels, n_ch=n_ch, d=d, layers=layers, heads=heads, ff=ff, dropout=dropout,
                           anchor=anchor)
        self.n_ch = n_ch
        self.anchor = anchor
        self.in_proj = nn.Linear(n_mels, d)
        self.ch_emb = nn.Parameter(torch.randn(n_ch, d) * 0.02)
        self.layers = nn.ModuleList(_Layer(d, heads, ff, dropout) for _ in range(layers))
        self.ln_out = nn.LayerNorm(d)
        self.out_proj = nn.Linear(d, n_mels)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.last_attn = None

    def forward(self, mels, record=False, n_frames=None):
        """mels (B, M, 80, F) -> (B, 80, F) = mels[:, anchor] + residual. n_frames (B,): content frames per
        example; the residual is zeroed beyond them (padding frames: transcribe never feeds them)."""
        b, m, c, f = mels.shape
        if m != self.n_ch:
            raise ValueError(f"front end expects {self.n_ch} hydrophones, got {m}")
        x = self.in_proj(mels.permute(0, 3, 1, 2).reshape(b * f, m, c)) + self.ch_emb
        attn = []
        for layer in self.layers:
            x, p = layer(x)
            attn.append(p.detach())
        self.last_attn = attn if record else None
        r = self.out_proj(self.ln_out(x.mean(dim=1))).view(b, f, c).permute(0, 2, 1)   # (B, 80, F)
        if n_frames is not None:
            keep = torch.arange(f, device=r.device)[None] < torch.as_tensor(n_frames, device=r.device)[:, None]
            r = torch.where(keep[:, None], r, torch.zeros((), dtype=r.dtype, device=r.device))
        return mels[:, self.anchor] + r


def multichannel_log_mel(audio, padding=0, device=None):
    """(M, T) float audio -> (M, 80, F): Whisper's log_mel_spectrogram per hydrophone, separately."""
    import whisper

    a = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)) if not torch.is_tensor(audio) else audio
    if a.dim() != 2:
        raise ValueError(f"expected (M, T) audio, got shape {tuple(a.shape)}")
    return torch.stack([whisper.log_mel_spectrogram(a[c], padding=padding, device=device)
                        for c in range(a.shape[0])])


@contextlib.contextmanager
def array_transcribe_mel(frontend):
    """Inside the block, model.transcribe takes (M, T) audio and decodes the front end's log-mel."""
    mod = sys.modules["whisper.transcribe"]
    orig = mod.log_mel_spectrogram
    dev = next(frontend.parameters()).device

    def log_mel(audio, n_mels=80, padding=0, device=None):
        if n_mels != frontend.config["n_mels"]:
            raise ValueError(f"n_mels {n_mels} != front end's {frontend.config['n_mels']}")
        shape = tuple(audio.shape)
        if len(shape) != 2 or shape[0] != frontend.n_ch:
            raise ValueError(f"array front end needs ({frontend.n_ch}, T) audio, got {shape}")
        mels = multichannel_log_mel(audio, padding)              # CPU, as transcribe's own call
        with torch.no_grad():                                    # content frames = T // 160 (hop)
            return frontend(mels.to(dev).float()[None], n_frames=[shape[1] // 160])[0]

    mod.log_mel_spectrogram = log_mel
    try:
        yield
    finally:
        mod.log_mel_spectrogram = orig


def save_state(fe):
    return {"config": dict(fe.config), "state": {k: v.detach().cpu() for k, v in fe.state_dict().items()}}


def load_frontend(d, device):
    fe = ArrayFrontEnd(**d["config"])
    fe.load_state_dict(d["state"])
    return fe.to(device).eval()
