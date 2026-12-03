"""P1b noise-gap FiLM: FiLMDemucs starts exactly at the wrapped Demucs and conditions on the gap."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip("denoiser")
from denoiser.demucs import Demucs  # noqa: E402
from src import film  # noqa: E402


def tiny():
    torch.manual_seed(0)
    return Demucs(hidden=4, depth=2, resample=1)


def inputs(b=2, t=8000, g=3040, seed=1):
    gen = torch.Generator().manual_seed(seed)
    return 0.05 * torch.randn(b, 1, t, generator=gen), 0.01 * torch.randn(b, g, generator=gen)


def _move_film(m, v=0.5):
    with torch.no_grad():
        for lin in m.gamma:
            lin.weight.fill_(v)


def test_identity_at_init():
    d = tiny()
    m = film.FiLMDemucs(d, emb_dim=8)
    mix, gap = inputs()
    with torch.no_grad():
        torch.testing.assert_close(m(mix, gap), d(mix), atol=1e-6, rtol=0)
    assert m.last_film_dev == pytest.approx(0.0, abs=1e-7)


def test_gap_changes_output_after_weights_move():
    m = film.FiLMDemucs(tiny(), emb_dim=8)
    _move_film(m)
    mix, gap = inputs()
    with torch.no_grad():
        a, b = m(mix, gap), m(mix, 3 * gap.flip(-1))
    assert (a - b).abs().max() > 1e-6 and m.last_film_dev > 0


def test_any_gap_length_and_silent_gap_finite():
    m = film.FiLMDemucs(tiny(), emb_dim=8)
    _move_film(m)
    mix, _ = inputs()
    for g in (torch.randn(2, 1500), torch.randn(2, 4000), torch.zeros(2, 3040)):
        with torch.no_grad():
            y = m(mix, g)
        assert y.shape == mix.shape and torch.isfinite(y).all()


def test_grad_reaches_encoder_once_film_nonzero():
    m = film.FiLMDemucs(tiny(), emb_dim=8)
    _move_film(m, 0.1)
    mix, gap = inputs()
    m(mix, gap).pow(2).mean().backward()
    enc = [p for p in m.noise_encoder.parameters()]
    assert all(p.grad is not None for p in enc) and sum(p.grad.abs().sum() for p in enc) > 0
    new = {id(p) for p in m.new_parameters()}
    assert new == {id(p) for p in m.parameters()} - {id(p) for p in m.demucs.parameters()}


def test_state_dict_roundtrip_strict():
    m = film.FiLMDemucs(tiny(), emb_dim=8)
    _move_film(m)
    m2 = film.FiLMDemucs(tiny(), emb_dim=8)
    m2.load_state_dict(m.state_dict())
    mix, gap = inputs()
    with torch.no_grad():
        torch.testing.assert_close(m2(mix, gap), m(mix, gap))
