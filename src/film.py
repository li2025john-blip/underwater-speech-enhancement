"""P1b noise-gap FiLM conditioning for denoiser's Demucs (demucs_film_noise).

**Experimental (not in the report's main results; described in its appendix).**

FiLMDemucs replays `denoiser.demucs.Demucs.forward` and, after encoder layer i, applies
h' = gamma_i(z) * h + beta_i(z) per channel (broadcast over time). z = NoiseEncoder(gap) is a 64-d
embedding of the example's noise-only gap. gamma/beta are Linear layers with zero weights,
gamma bias 1 and beta bias 0, so at initialization the output equals the wrapped Demucs exactly.

The gap is divided by the same (floor + std(input)) Demucs uses to normalize the input, so z sees
the noise level relative to the received signal, not only its absolute level.
"""
import torch
import torch.nn.functional as F
from torch import nn


class NoiseEncoder(nn.Module):
    """(B, G) gap waveform -> (B, emb_dim). Strided 1-D CNN, mean-pooled over time; any G >= 85."""

    def __init__(self, emb_dim=64, widths=(32, 64, 128)):
        super().__init__()
        layers, cin = [], 1
        for w in widths:
            layers += [nn.Conv1d(cin, w, 8, 4), nn.ReLU()]
            cin = w
        self.conv = nn.Sequential(*layers)
        self.out = nn.Linear(cin, emb_dim)

    def forward(self, gap):
        return self.out(self.conv(gap[:, None]).mean(-1))


class FiLMDemucs(nn.Module):
    def __init__(self, demucs, emb_dim=64):
        super().__init__()
        self.demucs = demucs
        self.noise_encoder = NoiseEncoder(emb_dim)
        chans = [enc[0].out_channels for enc in demucs.encoder]
        self.gamma = nn.ModuleList(nn.Linear(emb_dim, c) for c in chans)
        self.beta = nn.ModuleList(nn.Linear(emb_dim, c) for c in chans)
        with torch.no_grad():
            for g, b in zip(self.gamma, self.beta):
                g.weight.zero_(), g.bias.fill_(1.0), b.weight.zero_(), b.bias.zero_()
        self.sample_rate = demucs.sample_rate
        self.last_film_dev = 0.0

    def new_parameters(self):
        return [p for m in (self.noise_encoder, self.gamma, self.beta) for p in m.parameters()]

    def forward(self, mix, gap):
        from denoiser.resample import downsample2, upsample2

        d = self.demucs
        if mix.dim() == 2:
            mix = mix.unsqueeze(1)
        if d.normalize:
            std = mix.mean(dim=1, keepdim=True).std(dim=-1, keepdim=True)
            mix = mix / (d.floor + std)
            gap = gap / (d.floor + std[:, 0])
        else:
            std = 1
        z = self.noise_encoder(gap.to(mix.dtype))
        length = mix.shape[-1]
        x = F.pad(mix, (0, d.valid_length(length) - length))
        for _ in range({1: 0, 2: 1, 4: 2}[d.resample]):
            x = upsample2(x)
        skips, dev = [], []
        for encode, g, b in zip(d.encoder, self.gamma, self.beta):
            gz, bz = g(z), b(z)
            dev.append(((gz - 1).abs().mean() + bz.abs().mean()).detach())
            x = gz[..., None] * encode(x) + bz[..., None]
            skips.append(x)
        self.last_film_dev = float(torch.stack(dev).float().mean())
        x = x.permute(2, 0, 1)
        x, _ = d.lstm(x)
        x = x.permute(1, 2, 0)
        for decode in d.decoder:
            x = x + skips.pop(-1)[..., :x.shape[-1]]
            x = decode(x)
        for _ in range({1: 0, 2: 1, 4: 2}[d.resample]):
            x = downsample2(x)
        return std * x[..., :length]


def film_model(cfg):
    """dns64 (pretrained) wrapped with noise-gap FiLM at identity."""
    from denoiser import pretrained
    return FiLMDemucs(getattr(pretrained, cfg["baselines"]["demucs_model"])(),
                      emb_dim=cfg["train"].get("emb_dim", 64))
