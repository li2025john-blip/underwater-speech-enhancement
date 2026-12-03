"""P1a ASR-aware loss: L_ASR = mean ||E(y_hat) - E(y)||^2 on frozen Whisper encoder features.

- `log_mel`: differentiable float32 re-implementation of `whisper.log_mel_spectrogram` for a batch,
  with the max-8 dynamic-range clamp taken per example (Whisper takes it over the whole tensor,
  which would couple batch items).
- `encode_trimmed`: the Whisper encoder's forward pass with `positional_embedding[:T]` for a T-token
  input instead of asserting the 30 s (1500-token) shape. A 4 s crop = 400 mel frames = 200 tokens.
  Identical to `encoder(mel)` at full length; on a short crop it differs from the 30 s pass because
  attention no longer sees the padding (measured by scripts/asr_feature_gap.py).
- `WhisperFeatureLoss`: scales estimate and target to the same RMS (level-free), log-mel in float32,
  encoder optionally under autocast, squared error in float32. Whisper is frozen and in eval mode;
  the target branch runs without gradient.
"""
import contextlib

import torch

N_FFT, HOP, N_MELS = 400, 160, 80


def log_mel(audio):
    """(B, T) float audio at 16 kHz -> (B, 80, T // 160) Whisper log-mel, float32, differentiable."""
    import whisper

    with torch.autocast(audio.device.type, enabled=False):
        audio = audio.float()
        win = torch.hann_window(N_FFT, device=audio.device)
        stft = torch.stft(audio, N_FFT, HOP, window=win, return_complex=True)
        mag = stft[..., :-1].abs() ** 2
        mel = whisper.audio.mel_filters(audio.device, N_MELS) @ mag
        log_spec = torch.clamp(mel, min=1e-10).log10()
        peak = log_spec.amax(dim=(-2, -1), keepdim=True)
        log_spec = torch.maximum(log_spec, peak - 8.0)
        return (log_spec + 4.0) / 4.0


def encode_trimmed(encoder, mel):
    """Whisper AudioEncoder forward on (B, 80, F) mel with the position table trimmed to F // 2."""
    import torch.nn.functional as F

    x = F.gelu(encoder.conv1(mel))
    x = F.gelu(encoder.conv2(x)).permute(0, 2, 1)
    pos = encoder.positional_embedding
    if x.shape[1] > pos.shape[0]:
        raise ValueError(f"{x.shape[1]} tokens > Whisper's {pos.shape[0]}-token context")
    x = (x + pos[:x.shape[1]]).to(x.dtype)
    for block in encoder.blocks:
        x = block(x)
    return encoder.ln_post(x)


class WhisperFeatureLoss:
    """Callable loss(est, ref) on (B, T) audio; not an nn.Module so Whisper stays out of state_dicts."""

    def __init__(self, whisper_model, target_rms, amp_dtype=None, eps=1e-7):
        whisper_model.eval()
        for p in whisper_model.parameters():
            p.requires_grad_(False)
        self.encoder, self.target_rms, self.amp_dtype, self.eps = whisper_model.encoder, target_rms, amp_dtype, eps

    def features(self, audio):
        a = audio.float()
        a = a * (self.target_rms / (a.pow(2).mean(-1, keepdim=True).sqrt() + self.eps))
        mel = log_mel(a)
        amp = (torch.autocast(mel.device.type, dtype=self.amp_dtype) if self.amp_dtype is not None
               and mel.device.type == "cuda" else contextlib.nullcontext())
        with amp:
            z = encode_trimmed(self.encoder, mel)
        return z.float()

    def __call__(self, est, ref):
        with torch.no_grad():
            z_ref = self.features(ref)
        return (self.features(est) - z_ref).pow(2).mean()
