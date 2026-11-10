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


# --- phase-compensated segmental SI-SDR (CLAUDE.md Block 1) ---------------------------------

from scipy.signal import butter, hilbert, sosfiltfilt  # noqa: E402

from src.metrics import bootstrap_ci, bootstrap_indices, paired_diff_ci, si_sdr_pc, word_errors  # noqa: E402

FS = 16000
SEG = 4000   # 250 ms


def speechlike(n=FS * 3, seed=0):
    x = np.random.default_rng(seed).standard_normal(n)
    return sosfiltfilt(butter(6, [300, 3400], "bandpass", fs=FS, output="sos"), x)


def rotate_segments(x, phases, seg=SEG):
    z = hilbert(x)
    out = np.empty_like(x)
    for k, s in enumerate(range(0, len(x), seg)):
        out[s:s + seg] = np.real(z[s:s + seg] * np.exp(1j * phases[k % len(phases)]))
    return out


def test_si_sdr_pc_identity_is_high():
    x = speechlike()
    # Not infinite: within a segment x and its Hilbert transform are not exactly orthogonal,
    # so the fitted phase is slightly off zero (about 70 dB here).
    assert si_sdr_pc(x, x, FS, 0.25) > 60


def test_si_sdr_pc_undoes_per_segment_phase_rotation():
    # Catches: no rotation (plain SI-SDR, about -3 dB here), one global phase, or the wrong sign of
    # the correction (doubles the rotation instead of undoing it).
    x = speechlike()
    phases = np.random.default_rng(1).uniform(-np.pi, np.pi, 12)
    y = rotate_segments(x, phases)
    assert si_sdr(x, y) < 0
    assert si_sdr_pc(x, y, FS, 0.25) > 15


def test_si_sdr_pc_is_scale_invariant():
    x = speechlike()
    y = rotate_segments(x, [0.3, 2.0, -1.0]) + 0.1 * speechlike(seed=5)
    assert si_sdr_pc(x, 4.0 * y, FS, 0.25) == pytest.approx(si_sdr_pc(x, y, FS, 0.25), abs=1e-6)


def test_si_sdr_pc_independent_noise_stays_low():
    # The per-segment phase fit must not manufacture agreement out of unrelated audio.
    assert si_sdr_pc(speechlike(seed=0), speechlike(seed=9), FS, 0.25) < -10


def test_si_sdr_pc_tracks_additive_noise_level():
    # With the phase already right, si_sdr_pc ~ plain SI-SDR (20 dB noise -> about 20 dB).
    x = speechlike()
    n = speechlike(seed=3)
    y = x + 0.1 * n * np.linalg.norm(x) / np.linalg.norm(n)
    assert si_sdr_pc(x, y, FS, 0.25) == pytest.approx(si_sdr(x, y), abs=0.5)


def test_si_sdr_pc_rejects_length_mismatch():
    with pytest.raises(ValueError):
        si_sdr_pc(np.ones(100), np.ones(99), FS, 0.25)


# --- per-utterance word errors and bootstrap --------------------------------------------------

def test_word_errors_counts_after_normalization():
    assert word_errors("THE CAT SAT DOWN", "the cat sat") == (1, 4)
    assert word_errors("MISTER QUILTER", "Mr. Quilter") == (0, 2)
    assert word_errors("A B", "a b c d") == (2, 2)            # insertions count


def test_word_errors_sum_to_corpus_wer():
    refs = ["THE CAT SAT DOWN", "HELLO WORLD", "ONE TWO THREE"]
    hyps = ["the cat sat", "hello there world", "one two three"]
    e, w = zip(*(word_errors(r, h) for r, h in zip(refs, hyps)))
    assert sum(e) / sum(w) == pytest.approx(corpus_wer(refs, hyps))


def test_bootstrap_indices_are_stable_and_keyed():
    a = bootstrap_indices(230, ("test_seen", "all", 0), 7, 50)
    assert a.shape == (50, 7) and a.min() >= 0 and a.max() < 7
    np.testing.assert_array_equal(a, bootstrap_indices(230, ("test_seen", "all", 0), 7, 50))
    assert not np.array_equal(a, bootstrap_indices(230, ("test_seen", "all", 5), 7, 50))


def test_bootstrap_ci_resamples_utterances_corpus_level():
    # Catches: resampling words, or averaging per-utterance WERs instead of sum(err)/sum(words).
    errors, words = np.array([0, 10]), np.array([10, 10])
    idx = np.array([[0, 0], [1, 1], [0, 1], [1, 0]])
    lo, hi = bootstrap_ci(errors, words, idx, 1.0)        # 100% interval = min/max of replicates
    assert (lo, hi) == (0.0, 1.0)
    errors, words = np.array([1, 10]), np.array([1, 100])  # corpus 11/101, mean of rates 0.55
    lo, hi = bootstrap_ci(errors, words, np.array([[0, 1]] * 3), 0.95)
    assert lo == hi == pytest.approx(11 / 101)


def test_paired_diff_ci_identical_methods_is_zero():
    e, w = np.array([1, 2, 3, 0]), np.array([5, 5, 5, 5])
    idx = bootstrap_indices(230, ("x",), 4, 200)
    assert paired_diff_ci(e, e, w, idx, 0.95) == (0.0, 0.0)


def test_paired_diff_ci_uses_same_indices_for_both():
    # B is A minus exactly one error on every utterance: with paired resampling every replicate
    # differs by sum(1)/sum(words) = 1/5; unpaired resampling would spread the interval.
    ea, w = np.array([3, 1, 4, 1, 5]), np.full(5, 5)
    lo, hi = paired_diff_ci(ea, ea - 1, w, bootstrap_indices(230, ("y",), 5, 500), 0.95)
    assert lo == pytest.approx(-0.2) and hi == pytest.approx(-0.2)


def test_word_error_counts_splits_sub_del_ins():
    from src.metrics import word_error_counts
    assert word_error_counts("THE CAT SAT DOWN", "the cat sat") == {"sub": 0, "del": 1, "ins": 0, "words": 4}
    assert word_error_counts("A B", "a b c d") == {"sub": 0, "del": 0, "ins": 2, "words": 2}
    assert word_error_counts("THE CAT", "the dog") == {"sub": 1, "del": 0, "ins": 0, "words": 2}
    assert word_error_counts("THE CAT", "") == {"sub": 0, "del": 2, "ins": 0, "words": 2}   # empty hyp


def test_word_errors_is_the_sum_of_the_counts():
    from src.metrics import word_error_counts
    for r, h in [("THE CAT SAT DOWN", "the cat sat on a mat"), ("HELLO WORLD", "yellow")]:
        c = word_error_counts(r, h)
        assert word_errors(r, h) == (c["sub"] + c["del"] + c["ins"], c["words"])
