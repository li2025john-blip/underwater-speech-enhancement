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


def _log10_mel(a, padding=0, device=None, n_mels=80):
    """Whisper's log_mel_spectrogram up to (and including) log10, with the same ops in the same order."""
    import whisper.audio as wa

    if device is not None:
        a = a.to(device)
    if padding > 0:
        a = F.pad(a, (0, padding))
    window = torch.hann_window(wa.N_FFT).to(a.device)
    stft = torch.stft(a, wa.N_FFT, wa.HOP_LENGTH, window=window, return_complex=True)
    mel_spec = wa.mel_filters(a.device, n_mels) @ (stft[..., :-1].abs() ** 2)
    return torch.clamp(mel_spec, min=1e-10).log10()


def multichannel_log_mel(audio, padding=0, device=None, shared_anchor=None):
    """(M, T) float audio -> (M, 80, F). Default: Whisper's log_mel_spectrogram per hydrophone, separately.
    shared_anchor=k (whisper_lora_array_v2_2k): ONE normalization for all sources, the anchor's (floor =
    anchor's max - 8, then (x + 4) / 4), so relative levels are kept; the anchor's own log-mel is exactly Whisper's."""
    import whisper

    a = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)) if not torch.is_tensor(audio) else audio
    if a.dim() != 2:
        raise ValueError(f"expected (M, T) audio, got shape {tuple(a.shape)}")
    if shared_anchor is None:
        return torch.stack([whisper.log_mel_spectrogram(a[c], padding=padding, device=device)
                            for c in range(a.shape[0])])
    logs = [_log10_mel(a[c], padding, device) for c in range(a.shape[0])]
    floor = logs[shared_anchor].max() - 8.0
    return torch.stack([(torch.maximum(x, floor) + 4.0) / 4.0 for x in logs])


class ArrayFrontEndV2(nn.Module):
    """whisper_lora_array_v2_2k. Per source: shared-normalized log-mel -> Conv1d over +-context frames (80 -> d)
    + source embedding; pre-LN layers attend across the sources of each frame; a zero-initialized Linear(d, 1)
    gives per-frame softmax selection weights over the sources (uniform at init); the weighted sum of the
    sources' log-mels is blended into the anchor by a scalar gate initialized to 0:
        out = anchor + gate * (sum_s w_s * mel_s - anchor)        (= anchor exactly at init)"""

    def __init__(self, n_mels=80, n_ch=5, d=64, layers=2, heads=2, ff=256, dropout=0.1, anchor=4, context=5,
                 kind="v2", shared_norm=True):
        super().__init__()
        if not 0 <= anchor < n_ch:
            raise ValueError(f"anchor {anchor} outside 0..{n_ch - 1}")
        self.config = dict(n_mels=n_mels, n_ch=n_ch, d=d, layers=layers, heads=heads, ff=ff, dropout=dropout,
                           anchor=anchor, context=context, kind="v2", shared_norm=bool(shared_norm))
        self.n_ch, self.anchor = n_ch, anchor
        self.conv = nn.Conv1d(n_mels, d, 2 * context + 1, padding=context)
        self.ch_emb = nn.Parameter(torch.randn(n_ch, d) * 0.02)
        self.layers = nn.ModuleList(_Layer(d, heads, ff, dropout) for _ in range(layers))
        self.ln_out = nn.LayerNorm(d)
        self.sel = nn.Linear(d, 1)
        nn.init.zeros_(self.sel.weight)
        nn.init.zeros_(self.sel.bias)
        self.gate = nn.Parameter(torch.zeros(()))
        self.last_attn = self.last_weights = None

    def forward(self, mels, record=False, n_frames=None):
        b, m, c, f = mels.shape
        if m != self.n_ch:
            raise ValueError(f"front end expects {self.n_ch} sources, got {m}")
        h = self.conv(mels.reshape(b * m, c, f)).view(b, m, -1, f)             # (B, M, d, F)
        x = h.permute(0, 3, 1, 2).reshape(b * f, m, -1) + self.ch_emb          # (B*F, M, d)
        attn = []
        for layer in self.layers:
            x, p = layer(x)
            attn.append(p.detach())
        w = torch.softmax(self.sel(self.ln_out(x)).squeeze(-1), dim=-1).view(b, f, m)   # (B, F, M)
        self.last_attn = attn if record else None
        self.last_weights = w.detach() if record else None
        anchor = mels[:, self.anchor]
        sel = torch.einsum("bfm,bmcf->bcf", w, mels)
        r = self.gate * (sel - anchor)
        if n_frames is not None:
            keep = torch.arange(f, device=r.device)[None] < torch.as_tensor(n_frames, device=r.device)[:, None]
            r = torch.where(keep[:, None], r, torch.zeros((), dtype=r.dtype, device=r.device))
        return anchor + r


@contextlib.contextmanager
def array_transcribe_mel(frontend):
    """Inside the block, model.transcribe takes (M, T) audio and decodes the front end's log-mel."""
    mod = sys.modules["whisper.transcribe"]
    orig = mod.log_mel_spectrogram
    dev = next(frontend.parameters()).device

    def log_mel(audio, n_mels=80, padding=0, device=None):
        if hasattr(frontend, "log_mel_from_audio"):                 # whisper_lora_cbf_2k (STFT-domain front end)
            if n_mels != frontend.config["n_mels"]:
                raise ValueError(f"n_mels {n_mels} != front end's {frontend.config['n_mels']}")
            return frontend.log_mel_from_audio(audio, padding)
        if n_mels != frontend.config["n_mels"]:
            raise ValueError(f"n_mels {n_mels} != front end's {frontend.config['n_mels']}")
        shape = tuple(audio.shape)
        if len(shape) != 2 or shape[0] != frontend.n_ch:
            raise ValueError(f"array front end needs ({frontend.n_ch}, T) audio, got {shape}")
        sa = frontend.anchor if frontend.config.get("shared_norm") else None
        mels = multichannel_log_mel(audio, padding, shared_anchor=sa)   # CPU, as transcribe's own call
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
    kind = d["config"].get("kind")
    if kind == "cbf":
        from src.cbf_frontend import CBFFrontEnd
        cls = CBFFrontEnd
    else:
        cls = ArrayFrontEndV2 if kind == "v2" else ArrayFrontEnd
    fe = cls(**d["config"])
    fe.load_state_dict(d["state"])
    return fe.to(device).eval()
