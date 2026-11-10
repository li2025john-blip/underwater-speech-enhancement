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
    global _NORMALIZER
    import jiwer
    from whisper.normalizers import EnglishTextNormalizer

    if _NORMALIZER is None:
        _NORMALIZER = EnglishTextNormalizer()
    return float(jiwer.wer([_NORMALIZER(r) for r in refs], [_NORMALIZER(h) for h in hyps]))
