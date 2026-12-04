"""report_tables.py: final_table rows from results.csv, seed repeats (_s2, _s3) pooled into mean ± spread."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import report_tables as rt  # noqa: E402


def row(m, sp, snr, wer, lo=None, hi=None, fam="all"):
    return {"method": m, "split": sp, "family": fam, "snr_db": str(snr), "n_utts": "200", "n_words": "4000",
            "wer": str(wer), "wer_ci_lo": str(lo if lo is not None else wer - .02),
            "wer_ci_hi": str(hi if hi is not None else wer + .02)}


def test_base_name_strips_seed_suffix_anywhere():
    assert rt.base_name("whisper_lora_enc_2k_s2") == ("whisper_lora_enc_2k", 2)
    assert rt.base_name("delay_and_sum+whisper_lora_enc_das_2k_s3") == ("delay_and_sum+whisper_lora_enc_das_2k", 3)
    assert rt.base_name("whisper_lora_array_2k_s2_h0copy") == ("whisper_lora_array_2k_h0copy", 2)
    assert rt.base_name("raw") == ("raw", 1)
    assert rt.base_name("whisper_lora_2k") == ("whisper_lora_2k", 1)


def test_single_seed_keeps_ci_and_multi_seed_pools():
    rows = [row("raw", "test_seen", 0, .74, .70, .78),
            row("m", "test_seen", 0, .30), row("m_s2", "test_seen", 0, .32), row("m_s3", "test_seen", 0, .34),
            row("m", "val", 0, .1), row("m", "test_seen", 0, .5, fam="blue")]
    t = {(r["method"], r["split"], r["snr_db"]): r for r in rt.final_rows(rows)}
    assert set(t) == {("raw", "test_seen", "0"), ("m", "test_seen", "0")}
    r = t["raw", "test_seen", "0"]
    assert r["n_seeds"] == 1 and r["wer"] == pytest.approx(74.0) and r["wer_ci_lo"] == pytest.approx(70.0)
    m = t["m", "test_seen", "0"]
    assert m["n_seeds"] == 3 and m["wer"] == pytest.approx(32.0) and m["seed_sd"] == pytest.approx(2.0)
    assert (m["seed_min"], m["seed_max"]) == (pytest.approx(30.0), pytest.approx(34.0))
    assert m["seeds"] == "30.0/32.0/34.0"
    assert m["wer_ci_lo"] == pytest.approx(28.0)          # CI of the original seed (paired tests use it)


def test_markdown_cells():
    rows = [row("raw", "test_seen", 0, .74, .70, .78), row("m", "test_seen", 0, .30), row("m_s2", "test_seen", 0, .32)]
    md = rt.to_markdown(rt.final_rows(rows))
    assert "74.0 [70.0, 78.0]" in md and "31.0 ± 1.4 (n=2)" in md


def test_ablation_markdown_follows_stages_and_skips_missing():
    rows = [row("raw", sp, s, .5) for sp in rt.SPLITS for s in (0, 20)]
    rows += [row("delay_and_sum", sp, s, .4) for sp in rt.SPLITS for s in (0, 20)]
    md = rt.ablation_markdown(rt.final_rows(rows))
    assert md.index("raw") < md.index("delay_and_sum")
    assert "whisper_lora_fusion" not in md            # not scored -> no row
    assert "| seen 0 |" not in md and "50.0 [48.0, 52.0]" in md


def test_ablation_csv_rows_keep_milestone_columns():
    rows = [row("raw", sp, s, .5) for sp in rt.SPLITS for s in (0, 5, 10, 20)]
    out = rt.ablation_csv_rows(rt.final_rows(rows))
    assert [r["split"] for r in out] == ["test_seen", "test_unseen"]
    assert out[0]["method"] == "raw" and out[0]["wer_0db"] == "0.5000" and out[0]["n_seeds"] == 1
    assert list(out[0])[:7] == ["step", "method", "split", "wer_0db", "wer_5db", "wer_10db", "wer_20db"]
