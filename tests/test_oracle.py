"""Best-single-hydrophone oracle: per example, the hydrophone with the fewest plain-Whisper errors."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import evaluate as ev  # noqa: E402
import oracle_hydrophone as oh  # noqa: E402
from test_evaluate import CFG, make_split, write_outputs  # noqa: E402

METHODS = ["raw", "raw_h1", "raw_h2", "raw_h3"]


def test_best_hydrophone_fewest_errors_lowest_index_on_ties():
    per = {k: [{"id": "a", "errors": e}, {"id": "b", "errors": 2}] for k, e in enumerate([3, 1, 1, 5])}
    assert oh.best_hydrophone(per) == {"a": 1, "b": 0}


def test_oracle_folder_reuses_chosen_audio_and_caches(tmp_path):
    data, rows = make_split(tmp_path)
    for k, m in enumerate(METHODS):
        out = write_outputs(tmp_path, m, rows, noise=0.01 * (k + 1))
        ref = {r["id"]: r["transcript"] for r in rows}
        # hydrophone 2 is perfect, the others drop the last word
        asr = (lambda kk: lambda items: [ref[i] if kk == 2 else ref[i].rsplit(" ", 1)[0] for i, _ in items])(k)
        ev.score_examples(m, "test_seen", CFG, data, out, asr)
    choice = oh.build_oracle("test_seen", CFG, data, out, METHODS)
    assert set(choice.values()) == {2}
    def boom(items):
        raise AssertionError("re-transcribed")
    per = ev.score_examples("best_single_hydrophone", "test_seen", CFG, data, out, boom)
    assert sum(p["errors"] for p in per) == 0
    picks = list(csv.DictReader(open(out / "best_single_hydrophone" / "test_seen" / "choice.csv")))
    assert len(picks) == len(rows) and {p["hydrophone"] for p in picks} == {"2"}
