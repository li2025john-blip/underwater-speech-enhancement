"""whisper_lora_array_2k in train_whisper_lora.py: multichannel data, front end in loss/transcribe,
two lr groups, checkpoint round trip, val controls; default (mono) config unchanged."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import train_whisper_lora as tw  # noqa: E402
from src import array_frontend as af  # noqa: E402

whisper = pytest.importorskip("whisper")
FE_CFG = {"d": 64, "layers": 2, "heads": 2, "ff": 256, "dropout": 0.1, "lr": 1.0e-4}


@pytest.fixture
def tiny_root(tmp_path):
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        d = tmp_path / split
        d.mkdir()
        rows = []
        for i, fail in enumerate([False, True, False]):
            uid = f"{split}{i}"
            rx = rng.standard_normal((8000 + 800 * i, 4)) * 0.05
            rx[:, 3] = 0.125
            sf.write(d / f"{uid}_rx.flac", rx, 16000, subtype="PCM_16")
            rows.append({"id": uid, "transcript": "HELLO WORLD", "rx_path": f"{uid}_rx.flac", "align_fail": str(fail)})
        with open(d / "metadata.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return tmp_path


def _lc(root, **k):
    return {"data_root": str(root), "hydrophone": 0, **k}


def test_read_split_multichannel(tiny_root):
    items, exc = tw.read_split(_lc(tiny_root, hydrophones=[0, 1, 2, 3]), "train", True)
    assert exc == ["train1"] and [i for i, _, _ in items] == ["train0", "train2"]
    assert items[0][2].shape == (8000, 4) and items[0][2].dtype == np.int16
    assert np.all(items[0][2][:, 3] == 4096)


def test_default_config_unchanged(tiny_root):
    items, _ = tw.read_split(_lc(tiny_root), "train", False)
    assert items[0][2].shape == (8000,)
    tok = whisper.tokenizer.get_tokenizer(False)
    mel, _, _ = tw.batch_tensors(items[:2], tok, 16000, np.random.default_rng(0), 1.0, "cpu")
    assert mel.shape == (2, 80, 3000)


def test_batch_tensors_multichannel_shape(tiny_root):
    items, _ = tw.read_split(_lc(tiny_root, hydrophones=[0, 1, 2, 3]), "train", False)
    tok = whisper.tokenizer.get_tokenizer(False)
    mel, _, _ = tw.batch_tensors(items[:2], tok, 16000, np.random.default_rng(0), 1.0, "cpu")
    mono, _ = tw.read_split(_lc(tiny_root), "train", False)
    mel0, _, _ = tw.batch_tensors(mono[:2], tok, 16000, np.random.default_rng(0), 1.0, "cpu")
    assert mel.shape == (2, 4, 80, 3000) and torch.equal(mel[:, 0], mel0)


class _StubModel(torch.nn.Module):
    """logits from the mel: lets loss_fn run without Whisper."""
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(80, 7)

    def forward(self, mel, inp):
        return self.lin(mel.mean(-1))[:, None].expand(-1, inp.shape[1], -1)


def test_loss_with_init_frontend_equals_mono_loss():
    torch.manual_seed(0)
    model, fe = _StubModel(), af.ArrayFrontEnd().eval()
    mel = torch.randn(2, 4, 80, 30)
    inp, tgt = torch.zeros(2, 3, dtype=torch.long), torch.randint(0, 7, (2, 3))
    a = tw.loss_fn(model, mel, inp, tgt, torch.bfloat16, frontend=fe)
    b = tw.loss_fn(model, mel[:, 0], inp, tgt, torch.bfloat16)
    assert torch.equal(a, b)


def test_transcribe_all_with_frontend_uses_4ch_mel(tiny_root, monkeypatch):
    items, _ = tw.read_split(_lc(tiny_root, hydrophones=[0, 1, 2, 3]), "val", False)
    seen = []

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def transcribe(self, audio, **k):
            seen.append(sys.modules["whisper.transcribe"].log_mel_spectrogram(audio, 80, padding=480000))
            return {"text": "x"}

    fe = af.ArrayFrontEnd().eval()
    assert tw.transcribe_all(M(), items[:1], {"whisper": {"temperature": 0, "language": "en",
                             "condition_on_previous_text": False}}, frontend=fe) == ["x"]
    h0 = torch.from_numpy(items[0][2][:, 0].astype(np.float32) / 32768.0)
    assert torch.equal(seen[0].cpu(), whisper.log_mel_spectrogram(h0, padding=480000))


def test_optimizer_groups_and_lrs():
    lora = [torch.nn.Parameter(torch.zeros(3))]
    fe = af.ArrayFrontEnd()
    opt = tw.build_optimizer(lora, fe, {"lr": 5e-4, "weight_decay": 0.01, "array_frontend": FE_CFG})
    tw.set_lrs(opt, 2.5e-4)
    assert [g["lr"] for g in opt.param_groups] == pytest.approx([2.5e-4, 0.5e-4])
    assert sum(p.numel() for p in opt.param_groups[1]["params"]) == sum(p.numel() for p in fe.parameters())
    opt1 = tw.build_optimizer(lora, None, {"lr": 5e-4, "weight_decay": 0.01})
    assert len(opt1.param_groups) == 1


def test_checkpoint_roundtrip_restores_frontend_and_groups():
    lora = [torch.nn.Parameter(torch.zeros(3))]
    fe = af.ArrayFrontEnd()
    lc = {"lr": 5e-4, "weight_decay": 0.01, "array_frontend": FE_CFG}
    opt = tw.build_optimizer(lora, fe, lc)
    fe(torch.randn(1, 4, 80, 5)).sum().backward()
    lora[0].grad = torch.ones(3)
    opt.step()
    ck = {"frontend": af.save_state(fe), "optimizer": opt.state_dict()}
    fe2 = af.ArrayFrontEnd()
    opt2 = tw.build_optimizer(lora, fe2, lc)
    tw.restore_frontend(ck, fe2, opt2)
    for (k, v), v2 in zip(fe.state_dict().items(), fe2.state_dict().values()):
        assert torch.equal(v, v2), k
    assert len(opt2.state_dict()["state"]) == len(opt.state_dict()["state"])


# --- val controls ----------------------------------------------------------------------------

def test_control_inputs():
    rx = np.arange(40, dtype=np.int16).reshape(10, 4)
    keep = rx.copy()
    assert np.array_equal(tw.control_inputs(rx, "normal"), rx)
    allc = tw.control_inputs(rx, "copy_h0_all")
    assert all(np.array_equal(allc[:, c], rx[:, 0]) for c in range(4))
    for k in (1, 2, 3):
        o = tw.control_inputs(rx, f"copy_h0_to_{k}")
        assert np.array_equal(o[:, k], rx[:, 0])
        assert all(np.array_equal(o[:, c], rx[:, c]) for c in range(4) if c != k)
    assert np.array_equal(rx, keep)
    with pytest.raises(ValueError):
        tw.control_inputs(rx, "bogus")


def test_attention_stats_speech_frames_only():
    fe = af.ArrayFrontEnd(layers=1).eval()
    n_samples = 3200                                       # 20 speech frames
    stats = tw.AttentionStats(n_layers=1, heads=2, m=4)
    with torch.no_grad():
        fe(torch.randn(1, 4, 80, 3000), record=True)
    a = fe.last_attn[0]                                     # (3000, 2, 4, 4)
    stats.add(fe.last_attn, n_samples)
    want = a[:20].mean(0)
    torch.testing.assert_close(torch.tensor(stats.matrix()[0], dtype=torch.float64), want.double(), rtol=1e-6, atol=1e-8)
    keys = stats.key_marginals()                            # mean over queries -> (layers, heads, M)
    assert np.allclose(np.asarray(keys).sum(-1), 1.0)


def test_batch_tensors_returns_content_frames(tiny_root):
    items, _ = tw.read_split(_lc(tiny_root, hydrophones=[0, 1, 2, 3]), "train", False)
    tok = whisper.tokenizer.get_tokenizer(False)
    out = tw.batch_tensors(items[:2], tok, 16000, np.random.default_rng(0), 1.0, "cpu", with_frames=True)
    assert len(out) == 4 and out[3].tolist() == [len(rx) // 160 for _, _, rx in items[:2]]


def test_loss_fn_masks_padding_residual():
    torch.manual_seed(0)
    model, fe = _StubModel(), af.ArrayFrontEnd().eval()
    with torch.no_grad():
        fe.out_proj.bias.fill_(1.0)
    mel = torch.randn(1, 4, 80, 30)
    inp, tgt = torch.zeros(1, 3, dtype=torch.long), torch.randint(0, 7, (1, 3))
    seen = []
    model.forward = (lambda f: lambda m, i: seen.append(m) or f(m, i))(model.forward)
    tw.loss_fn(model, mel, inp, tgt, torch.bfloat16, frontend=fe, n_frames=torch.tensor([10]))
    assert torch.equal(seen[0][0, :, 10:], mel[0, 0, :, 10:]) and not torch.equal(seen[0][0, :, :10], mel[0, 0, :, :10])


def test_load_adapter_refuses_array_checkpoint(tmp_path):
    from src.lora import load_adapter
    p = tmp_path / "ck.pt"
    torch.save({"lora_config": {}, "adapter": {}, "frontend": af.save_state(af.ArrayFrontEnd())}, p)
    with pytest.raises(ValueError, match="front end"):
        load_adapter(torch.nn.Module(), p)


# --- whisper_lora_enc_das_2k: inputs from an outputs folder (e.g. delay_and_sum) -------------------

def test_read_split_input_root(tiny_root, tmp_path):
    out = tmp_path / "das" / "train"
    out.mkdir(parents=True)
    for i in (0, 2):
        sf.write(out / f"train{i}.flac", np.full(1600 + i, 0.25), 16000, subtype="PCM_16")
    lc = _lc(tiny_root, input_root=str(tmp_path / "das"))
    items, exc = tw.read_split(lc, "train", True)
    assert exc == ["train1"] and [i for i, _, _ in items] == ["train0", "train2"]
    assert items[1][2].shape == (1602,) and items[1][2].dtype == np.int16 and np.all(items[1][2] == 8192)
    assert items[0][1] == "HELLO WORLD"


def test_read_split_input_root_missing_file_raises(tiny_root, tmp_path):
    (tmp_path / "das" / "val").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        tw.read_split(_lc(tiny_root, input_root=str(tmp_path / "das")), "val", False)


def test_fairness_with_input_root_uses_evaluator_reference(tiny_root, tmp_path, monkeypatch):
    out = tmp_path / "das" / "val"
    out.mkdir(parents=True)
    for i in range(3):
        sf.write(out / f"val{i}.flac", np.full(1600, 0.1), 16000, subtype="PCM_16")
    import src.asr
    monkeypatch.setattr(src.asr, "transcribe", lambda audios, cfg: ["hello world"] * len(audios))
    monkeypatch.setattr(tw, "load_base", lambda cfg, dev: torch.nn.Linear(2, 2))
    monkeypatch.setattr(tw, "apply_lora", lambda m, lc: [])
    monkeypatch.setattr(tw, "transcribe_all", lambda m, items, cfg, frontend=None: ["hello world"] * len(items))
    lc = _lc(tiny_root, input_root=str(tmp_path / "das"), checkpoints=str(tmp_path / "ck"),
             fairness_tolerance_points=0.5)
    res = tw.fairness({}, lc, "cpu")
    assert res["raw_reference_wer"] == 0.0 and res["reference"].startswith("src.asr.transcribe")
    assert res["pass"]


# --- whisper_lora_array_das_2k: delay-and-sum output as a 5th token -------------------------------

def _das(tmp_path, split, ids_lens):
    out = tmp_path / "das" / split
    out.mkdir(parents=True)
    for uid, n in ids_lens:
        sf.write(out / f"{uid}.flac", np.full(n, -0.5), 16000, subtype="PCM_16")
    return str(tmp_path / "das")


def test_read_split_appends_input_root_channel(tiny_root, tmp_path):
    root = _das(tmp_path, "train", [("train0", 8000), ("train2", 9600)])
    lc = _lc(tiny_root, hydrophones=[0, 1, 2, 3], append_input_root=root)
    items, _ = tw.read_split(lc, "train", True)
    assert items[1][2].shape == (9600, 5) and np.all(items[1][2][:, 4] == -16384)
    assert np.all(items[1][2][:, 3] == 4096)                       # hydrophones unchanged


def test_read_split_append_length_mismatch_raises(tiny_root, tmp_path):
    root = _das(tmp_path, "train", [("train0", 7999), ("train2", 9600)])
    with pytest.raises(ValueError, match="length"):
        tw.read_split(_lc(tiny_root, hydrophones=[0, 1, 2, 3], append_input_root=root), "train", True)


def test_make_frontend_counts_appended_token():
    lc = {"hydrophones": [0, 1, 2, 3], "append_input_root": "x", "array_frontend": FE_CFG}
    fe = tw.make_frontend(lc, "cpu")
    assert fe.n_ch == 5 and fe.ch_emb.shape == (5, 64)
    assert tw.make_frontend({**lc, "append_input_root": None}, "cpu").n_ch == 4


def test_control_modes_include_appended_token():
    assert tw.control_modes(5) == ["normal", "copy_h0_all", "copy_h0_to_1", "copy_h0_to_2",
                                   "copy_h0_to_3", "copy_h0_to_4"]
    assert tw.control_modes(4) == ["normal", "copy_h0_all", "copy_h0_to_1", "copy_h0_to_2", "copy_h0_to_3"]
    rx = np.arange(15, dtype=np.int16).reshape(3, 5)
    assert np.array_equal(tw.control_inputs(rx, "copy_h0_to_4")[:, 4], rx[:, 0])


# --- whisper_lora_array_dasanchor_2k: residual base = the delay-and-sum token ----------------------

def test_make_frontend_passes_anchor():
    lc = {"hydrophones": [0, 1, 2, 3], "append_input_root": "x", "array_frontend": {**FE_CFG, "anchor": 4}}
    assert tw.make_frontend(lc, "cpu").anchor == 4


def test_control_modes_anchor():
    assert tw.control_modes(5, anchor=4) == ["normal", "copy_4_to_123", "copy_4_to_1", "copy_4_to_2",
                                             "copy_4_to_3", "copy_0_to_4"]
    assert tw.control_modes(5) == tw.control_modes(5, anchor=0)          # array_das_2k unchanged
    rx = np.arange(15, dtype=np.int16).reshape(3, 5)
    o = tw.control_inputs(rx, "copy_4_to_123")
    assert np.array_equal(o[:, 1:4], np.repeat(rx[:, 4:], 3, axis=1)) and np.array_equal(o[:, [0, 4]], rx[:, [0, 4]])
    o = tw.control_inputs(rx, "copy_4_to_2")
    assert np.array_equal(o[:, 2], rx[:, 4]) and np.array_equal(np.delete(o, 2, 1), np.delete(rx, 2, 1))
    assert np.array_equal(tw.control_inputs(rx, "copy_0_to_4")[:, 4], rx[:, 0])


def test_fairness_anchor_uses_anchor_input_and_evaluator_reference(tiny_root, tmp_path, monkeypatch):
    root = _das(tmp_path, "val", [("val0", 8000), ("val1", 8800), ("val2", 9600)])
    import src.asr
    seen = {}

    def fake_transcribe(audios, cfg):
        seen["ref"] = audios
        return ["hello world"] * len(audios)

    def fake_all(m, items, cfg, frontend=None):
        seen.setdefault("mono", items)
        return ["hello world"] * len(items)

    monkeypatch.setattr(src.asr, "transcribe", fake_transcribe)
    monkeypatch.setattr(tw, "load_base", lambda cfg, dev: torch.nn.Linear(2, 2))
    monkeypatch.setattr(tw, "apply_lora", lambda m, lc: [])
    monkeypatch.setattr(tw, "set_lora_enabled", lambda m, on: None)
    monkeypatch.setattr(tw, "transcribe_all", fake_all)
    lc = _lc(tiny_root, hydrophones=[0, 1, 2, 3], append_input_root=root, seed=0,
             array_frontend={**FE_CFG, "anchor": 4}, checkpoints=str(tmp_path / "ck"), fairness_tolerance_points=0.5)
    res = tw.fairness({}, lc, "cpu")
    assert all(np.all(a == -0.5) for a in seen["ref"])                     # reference on delay-and-sum
    assert all(np.all(rx == -16384) for _, _, rx in seen["mono"])          # plain model on delay-and-sum
    assert res["mel_max_abs_diff"] == 0.0 and "anchor 4" in res["reference"] and res["pass"]


# --- overnight queue: reload check for adapter-only checkpoints, several appended sources (fusion) ---

def test_reload_check_reports_reproduction(tiny_root, tmp_path, monkeypatch):
    import src.lora
    ckd = tmp_path / "ck"
    ckd.mkdir()
    (ckd / "best_wer.pt").write_bytes(b"x")
    monkeypatch.setattr(tw, "load_base", lambda cfg, dev: torch.nn.Linear(2, 2))
    monkeypatch.setattr(src.lora, "load_adapter", lambda m, p, device=None, allow_frontend=False:
                        {"step": 248, "val_wer": 0.0})
    seen = {}

    def fake_all(m, items, cfg, frontend=None):
        seen["shapes"] = [rx.shape for _, _, rx in items]
        return ["hello world"] * len(items)

    monkeypatch.setattr(tw, "transcribe_all", fake_all)
    res = tw.reload_check({}, _lc(tiny_root, checkpoints=str(ckd)), "cpu")
    assert res["reload_reproduces_logged"] and res["checkpoint_step"] == 248 and res["n_utts"] == 3
    assert all(len(s) == 1 for s in seen["shapes"])                          # mono h0
    assert (ckd / "reload.json").exists()


def test_read_split_appends_several_roots_in_order(tiny_root, tmp_path):
    a = _das(tmp_path / "a", "train", [("train0", 8000), ("train2", 9600)])
    b_dir = tmp_path / "b" / "m4a" / "train"
    b_dir.mkdir(parents=True)
    for uid, n in [("train0", 8000), ("train2", 9600)]:
        sf.write(b_dir / f"{uid}.flac", np.full(n, 0.25), 16000, subtype="PCM_16")
    lc = _lc(tiny_root, hydrophones=[0, 1, 2, 3], append_input_root=[a, str(tmp_path / "b" / "m4a")])
    items, _ = tw.read_split(lc, "train", True)
    assert items[1][2].shape == (9600, 6)
    assert np.all(items[1][2][:, 4] == -16384) and np.all(items[1][2][:, 5] == 8192)
    fe = tw.make_frontend({**lc, "array_frontend": {**FE_CFG, "anchor": 4}}, "cpu")
    assert fe.n_ch == 6 and fe.anchor == 4


def test_control_modes_fusion_extra_source():
    assert tw.control_modes(6, anchor=4) == ["normal", "copy_4_to_123", "copy_4_to_1", "copy_4_to_2",
                                             "copy_4_to_3", "copy_4_to_5", "copy_0_to_4"]


# --- whisper_lora_array_v2_2k ------------------------------------------------------------------------

V2_CFG = {**FE_CFG, "anchor": 4, "kind": "v2", "shared_norm": True, "context": 5, "gate_lr": 1e-2}


def test_make_frontend_v2_and_shared_anchor():
    lc = {"hydrophones": [0, 1, 2, 3], "append_input_root": "x", "array_frontend": V2_CFG}
    fe = tw.make_frontend(lc, "cpu")
    assert isinstance(fe, af.ArrayFrontEndV2) and fe.n_ch == 5 and fe.anchor == 4
    assert tw.shared_anchor(lc) == 4
    assert tw.shared_anchor({"array_frontend": {**FE_CFG, "anchor": 4}}) is None and tw.shared_anchor({}) is None


def test_batch_tensors_shared_norm(tiny_root, tmp_path):
    root = _das(tmp_path, "train", [("train0", 8000), ("train2", 9600)])
    items, _ = tw.read_split(_lc(tiny_root, hydrophones=[0, 1, 2, 3], append_input_root=root), "train", True)
    import whisper as w
    tok = w.tokenizer.get_tokenizer(False, language="en", task="transcribe")
    mel, _, _ = tw.batch_tensors(items, tok, 16000, np.random.default_rng(0), 1.0, "cpu", shared_anchor=4)
    a = items[0][2].astype(np.float32) / 32768.0
    ref = af.multichannel_log_mel(w.pad_or_trim(torch.from_numpy(a).T.contiguous()), shared_anchor=4)
    assert torch.equal(mel[0], ref)


def test_frontend_stats_at_init_and_snr_bins():
    torch.manual_seed(0)
    fe = af.ArrayFrontEndV2(n_ch=5, anchor=4).eval()
    rng = np.random.default_rng(0)
    items = [(f"u{i}", "x", (rng.standard_normal((3200, 5)) * 1000).astype(np.int16)) for i in range(4)]
    st = tw.frontend_stats(fe, items, {"u0": -3.0, "u1": 4.0, "u2": 9.0, "u3": 25.0}, "cpu")
    assert st["gate"] == 0.0 and st["frames"] == 4 * 20
    assert set(st["weights_by_snr"]) == {"~0 dB (<2.5)", "~5 dB (2.5-7.5)", "~10 dB (7.5-15)", "~20 dB (>=15)"}
    for w in [st["weights_all"], *st["weights_by_snr"].values()]:
        np.testing.assert_allclose(w, [0.2] * 5, atol=1e-6)


def test_optimizer_v2_gate_has_own_lr_and_no_decay():
    lora = [torch.nn.Parameter(torch.zeros(3))]
    fe = af.ArrayFrontEndV2(n_ch=5, anchor=4)
    opt = tw.build_optimizer(lora, fe, {"lr": 5e-4, "weight_decay": 0.01,
                                        "array_frontend": {**V2_CFG, "gate_lr": 1e-2}})
    tw.set_lrs(opt, 2.5e-4)
    assert [g["lr"] for g in opt.param_groups] == pytest.approx([2.5e-4, 0.5e-4, 0.5e-2])
    assert opt.param_groups[2]["params"] == [fe.gate] and opt.param_groups[2]["weight_decay"] == 0.0
    n = sum(p.numel() for g in opt.param_groups[1:] for p in g["params"])
    assert n == sum(p.numel() for p in fe.parameters())
