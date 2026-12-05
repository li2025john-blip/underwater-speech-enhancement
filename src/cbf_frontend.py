"""whisper_lora_cbf_2k: learned complex beamformer in Whisper's STFT domain (user 2026-12-04).

**Experimental (not in the report's main results; described in its appendix).**

Input: per-utterance aligned hydrophones (scripts/align_rx.py), (C=4, T). Per hydrophone, Whisper's own STFT
(n_fft 400, hop 160, Hann; last frame dropped, as whisper.log_mel_spectrogram). Per frame, one token per
hydrophone: scaled log-magnitude over the 201 bins, cos and sin of its phase difference from hydrophone 0
(603 values) -> Linear to d + hydrophone embedding -> pre-LN layers across the C tokens of that frame ->
Linear(d, 2 * 201) (zero-initialized) = complex deltas; weights w_c(t, f) = 1/C + delta.
Y = sum_c w_c X_c -> |Y|^2 -> Whisper's mel filterbank -> log10 -> Whisper's normalization (max - 8, (x + 4) / 4).
At initialization w = 1/C: the output is Whisper's log-mel of the mean of the aligned channels' spectra.
"""
import torch
from torch import nn
import torch.nn.functional as F

from src.array_frontend import _Layer


def whisper_stft(audio, padding=0, device=None):
    """(C, T) float audio -> (C, 201, frames) complex, exactly whisper.log_mel_spectrogram's STFT, per channel."""
    import whisper.audio as wa

    out = []
    for c in range(audio.shape[0]):
        a = audio[c]
        if device is not None:
            a = a.to(device)
        if padding > 0:
            a = F.pad(a, (0, padding))
        window = torch.hann_window(wa.N_FFT).to(a.device)
        out.append(torch.stft(a, wa.N_FFT, wa.HOP_LENGTH, window=window, return_complex=True)[..., :-1])
    return torch.stack(out)


def mel_from_spec(spec, n_mels=80):
    """(..., 201, F) complex -> Whisper's normalized log-mel (..., 80, F), per example (leading dims)."""
    import whisper.audio as wa

    mel_spec = wa.mel_filters(spec.device, n_mels) @ (spec.abs() ** 2)
    log_spec = torch.clamp(mel_spec, min=1e-10).log10()
    if log_spec.dim() == 2:
        log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
    else:
        log_spec = torch.maximum(log_spec, log_spec.amax(dim=(-2, -1), keepdim=True) - 8.0)
    return (log_spec + 4.0) / 4.0


class CBFFrontEnd(nn.Module):
    def __init__(self, n_bins=201, n_ch=4, d=64, layers=2, heads=2, ff=256, dropout=0.1, n_mels=80, kind="cbf"):
        super().__init__()
        self.config = dict(n_bins=n_bins, n_ch=n_ch, d=d, layers=layers, heads=heads, ff=ff, dropout=dropout,
                           n_mels=n_mels, kind="cbf")
        self.n_ch, self.n_bins, self.anchor = n_ch, n_bins, 0
        self.in_proj = nn.Linear(3 * n_bins, d)
        self.ch_emb = nn.Parameter(torch.randn(n_ch, d) * 0.02)
        self.layers = nn.ModuleList(_Layer(d, heads, ff, dropout) for _ in range(layers))
        self.ln_out = nn.LayerNorm(d)
        self.out_proj = nn.Linear(d, 2 * n_bins)
        self.reset_weights()
        self.last_attn = self.last_weights = None

    def reset_weights(self):
        """Weights back to 1/C (the 'weights frozen at initialization' control)."""
        with torch.no_grad():
            self.out_proj.weight.zero_()
            self.out_proj.bias.zero_()

    @staticmethod
    def features(spec):
        """(B, C, K, F) complex -> (B, F, C, 3K): scaled log-magnitude, cos and sin of the phase vs hydrophone 0."""
        logmag = (torch.clamp(spec.abs() ** 2, min=1e-10).log10() + 4.0) / 4.0
        dphi = torch.angle(spec * spec[:, :1].conj())
        return torch.cat([logmag, torch.cos(dphi), torch.sin(dphi)], dim=2).permute(0, 3, 1, 2)

    def forward(self, spec, n_frames=None, record=False):
        """spec (B, C, K, F) complex -> log-mel (B, 80, F). n_frames: content frames per example; frames from
        max(n_frames) + 3 on are all-zero spectra (zero padding) and are skipped (Y = 0 there whatever w is)."""
        b, c, k, f = spec.shape
        if c != self.n_ch:
            raise ValueError(f"front end expects {self.n_ch} hydrophones, got {c}")
        fm = f if n_frames is None else min(f, int(torch.as_tensor(n_frames).max()) + 3)
        s = spec[..., :fm]
        x = self.in_proj(self.features(s)).reshape(b * fm, c, -1) + self.ch_emb
        attn = []
        for layer in self.layers:
            x, p = layer(x)
            attn.append(p.detach())
        o = self.out_proj(self.ln_out(x)).view(b, fm, c, 2, k)
        w = (torch.complex(o[:, :, :, 0], o[:, :, :, 1]) + 1.0 / c).permute(0, 2, 3, 1)      # (B, C, K, Fm)
        self.last_attn = attn if record else None
        self.last_weights = w.detach() if record else None
        y = (w * s).sum(1)
        if fm < f:
            y = F.pad(y, (0, f - fm))
        return mel_from_spec(y, self.config["n_mels"])

    def log_mel_from_audio(self, audio, padding=0, device=None):
        """transcribe's log-mel call: (C, T) aligned audio -> (80, frames), front end applied (no grad)."""
        shape = tuple(audio.shape)
        if len(shape) != 2 or shape[0] != self.n_ch:
            raise ValueError(f"beamformer front end needs ({self.n_ch}, T) audio, got {shape}")
        a = torch.as_tensor(audio, dtype=torch.float32) if not torch.is_tensor(audio) else audio.float()
        spec = whisper_stft(a, padding)                                   # CPU, as transcribe's own call
        dev = next(self.parameters()).device
        with torch.no_grad():
            return self(spec.to(dev)[None], n_frames=[shape[1] // 160])[0]
