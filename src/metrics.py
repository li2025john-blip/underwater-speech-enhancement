"""QA metrics: SI-SDR and Whisper-normalized corpus WER (CLAUDE.md evaluation settings)."""
import numpy as np

_NORMALIZER = None


def si_sdr(ref, est):
    """Scale-invariant SDR in dB (zero-mean ref and estimate; Le Roux et al. 2019)."""
    ref = np.asarray(ref, dtype=float) - np.mean(ref)
    est = np.asarray(est, dtype=float) - np.mean(est)
    target = (np.dot(est, ref) / np.dot(ref, ref)) * ref
    noise = est - target
    with np.errstate(divide="ignore"):
        return float(10 * np.log10(np.dot(target, target) / max(np.dot(noise, noise), 1e-300)))


def corpus_wer(refs, hyps):
    """Corpus WER after whisper's EnglishTextNormalizer on both references and hypotheses."""
    import jiwer

    norm = _normalizer()
    return float(jiwer.wer([norm(r) for r in refs], [norm(h) for h in hyps]))


def _normalizer():
    global _NORMALIZER
    from whisper.normalizers import EnglishTextNormalizer

    if _NORMALIZER is None:
        _NORMALIZER = EnglishTextNormalizer()
    return _NORMALIZER


def word_error_counts(ref, hyp):
    """{"sub", "del", "ins", "words"} after EnglishTextNormalizer (jiwer alignment).

    Summing over utterances gives corpus-level substitution / deletion / insertion rates, which add
    up to the corpus WER.
    """
    import jiwer

    norm = _normalizer()
    r, h = norm(ref), norm(hyp)
    n = len(r.split())
    if not h.split():
        return {"sub": 0, "del": n, "ins": 0, "words": n}
    o = jiwer.process_words(r, h)
    return {"sub": o.substitutions, "del": o.deletions, "ins": o.insertions, "words": n}


def word_errors(ref, hyp):
    """(substitutions + deletions + insertions, reference words); see word_error_counts."""
    c = word_error_counts(ref, hyp)
    return c["sub"] + c["del"] + c["ins"], c["words"]


def si_sdr_pc(ref, est, fs, seg_s):
    """Phase-compensated segmental SI-SDR (dB).

    The received carrier phase drifts (CLAUDE.md Training notes), so plain SI-SDR scores phase the
    ear and Whisper ignore. Split into seg_s segments; in each, rotate the estimate's analytic
    signal (computed over the whole signal, so segment edges add no Hilbert artifacts) by the one
    phase that best matches the reference segment, phi = -angle(sum ref * z); then SI-SDR of the
    reassembled phase-corrected signal against the reference.
    """
    from scipy.signal import hilbert

    ref = np.asarray(ref, dtype=float)
    est = np.asarray(est, dtype=float)
    if ref.shape != est.shape or ref.ndim != 1:
        raise ValueError(f"si_sdr_pc needs equal-length 1-D signals, got {ref.shape} and {est.shape}")
    z = hilbert(est - est.mean())
    seg = int(round(seg_s * fs))
    out = np.empty_like(est)
    for s in range(0, len(est), seg):
        zs = z[s:s + seg]
        c = np.dot(ref[s:s + seg], zs)          # = sum ref * z (ref real)
        out[s:s + seg] = np.real(zs * np.exp(-1j * np.angle(c)))
    return si_sdr(ref, out)


def bootstrap_indices(base_seed, key, n, n_boot):
    """(n_boot, n) utterance resample indices, from a SHA-256 of (base_seed, key).

    Keyed by the group (split, family, SNR), not by method, so every method scored on a group uses
    the same resamples (paired comparison).
    """
    import hashlib

    h = hashlib.sha256(repr((int(base_seed), tuple(key))).encode()).digest()
    rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
    return rng.integers(0, n, size=(n_boot, n))


def _percentile_ci(reps, ci):
    q = 100 * (1 - ci) / 2
    return float(np.percentile(reps, q)), float(np.percentile(reps, 100 - q))


def bootstrap_ci(errors, words, idx, ci):
    """Percentile CI of corpus WER over utterance resamples idx (n_boot, n)."""
    errors, words = np.asarray(errors), np.asarray(words)
    return _percentile_ci(errors[idx].sum(1) / words[idx].sum(1), ci)


def paired_diff_ci(errors_a, errors_b, words, idx, ci):
    """Percentile CI of WER(B) - WER(A) with the same resample indices for both methods."""
    ea, eb, w = np.asarray(errors_a), np.asarray(errors_b), np.asarray(words)
    ws = w[idx].sum(1)
    lo, hi = _percentile_ci(eb[idx].sum(1) / ws - ea[idx].sum(1) / ws, ci)
    return round(lo, 12) + 0.0, round(hi, 12) + 0.0
