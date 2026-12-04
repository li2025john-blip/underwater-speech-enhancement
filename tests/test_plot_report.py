"""plot_report.py: the 'best learned front end' is picked by val WER (never test), and the figure is written."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import plot_report as pr  # noqa: E402


def r(m, sp, snr, wer, fam="all"):
    return {"method": m, "split": sp, "family": fam, "snr_db": str(snr), "wer": str(wer),
            "wer_ci_lo": str(wer - .02), "wer_ci_hi": str(wer + .02)}


def test_best_front_end_by_val_not_test():
    rows = [r("whisper_lora_array_2k", "val", "all", .25), r("whisper_lora_array_dasanchor_2k", "val", "all", .21),
            r("whisper_lora_array_2k", "test_seen", 0, .01), r("whisper_lora_array_dasanchor_2k", "test_seen", 0, .5)]
    assert pr.best_front_end(rows) == "whisper_lora_array_dasanchor_2k"


def test_figure_written(tmp_path):
    rows = []
    for m in pr.FIXED:
        for sp in ("test_seen", "test_unseen"):
            rows += [r(m, sp, s, .5 - s / 50) for s in (0, 5, 10, 20)]
    rows += [r("whisper_lora_array_2k", "val", "all", .25)] + [r("whisper_lora_array_2k", sp, s, .3) for sp in
                                                           ("test_seen", "test_unseen") for s in (0, 5, 10, 20)]
    rows += [r("whisper_lora_array_2k_s2", sp, s, .31) for sp in ("test_seen", "test_unseen") for s in (0, 5, 10, 20)]
    out = tmp_path / "f.png"
    pr.plot(rows, out)
    assert out.stat().st_size > 10000
