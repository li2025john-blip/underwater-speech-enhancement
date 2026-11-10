"""QA metric helpers: SI-SDR and normalized corpus WER (CLAUDE.md Whisper evaluation settings)."""
import numpy as np
import pytest

from src.metrics import corpus_wer, si_sdr


def test_si_sdr_is_scale_invariant():
    x = np.random.default_rng(0).standard_normal(16000)
    n = np.random.default_rng(1).standard_normal(16000)
    assert si_sdr(x, 3.0 * (x + 0.1 * n)) == pytest.approx(si_sdr(x, x + 0.1 * n), abs=1e-9)


def test_si_sdr_orthogonal_noise_20db():
    # est = x + n with n orthogonal to x and ||n||^2 = 0.01 ||x||^2 -> 10*log10(100) = 20 dB.
    t = np.arange(16000) / 16000
    x = np.sin(2 * np.pi * 440 * t)
    n = 0.1 * np.cos(2 * np.pi * 440 * t)   # orthogonal over whole cycles, power ratio 0.01
    assert si_sdr(x, x + n) == pytest.approx(20.0, abs=0.01)


def test_si_sdr_removes_mean():
    # Catches: no zero-mean step. x + 5 is x after mean removal (> 100 dB); without it the DC
    # counts as noise: 10*log10(0.5 / 25) = -17 dB.
    t = np.arange(16000) / 16000
    x = np.sin(2 * np.pi * 440 * t)
    assert si_sdr(x, x + 5.0) > 100


@pytest.mark.parametrize("refs, hyps, expected", [
    (["Hello, World!"], ["hello world"], 0.0),                  # case + punctuation
    (["THE CAT SAT DOWN"], ["the cat sat"], 0.25),              # one deletion / 4 words
    (["MISTER QUILTER"], ["Mr. Quilter"], 0.0),                 # EnglishTextNormalizer spelling
    (["a b", "c d e f"], ["a b", "c d"], 2 / 6),                # corpus-level, not mean of utts
])
def test_corpus_wer_normalizes_both_sides(refs, hyps, expected):
    assert corpus_wer(refs, hyps) == pytest.approx(expected)
