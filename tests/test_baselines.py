"""Block 2 baselines: raw (hydrophone 0), STFT Wiener (noise PSD from the gap), zero-shot Demucs."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from src.enhance import peak_guard, wiener_filter  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "configs" / "data.yaml"))
FS = 16000
WC = CFG["baselines"]["wiener"]


def speechlike(n, seed=0):
    """Band-limited noise with a 4 Hz on/off envelope (pauses give the Wiener filter work to do)."""
    x = sosfiltfilt(butter(6, [300, 3400], "bandpass", fs=FS, output="sos"),
                    np.random.default_rng(seed).standard_normal(n))
    return x * (np.sin(2 * np.pi * 4 * np.arange(n) / FS) > 0)


def snr_db(clean, est):
    g = np.dot(est, clean) / np.dot(clean, clean)
    return 10 * np.log10(np.sum((g * clean) ** 2) / np.sum((est - g * clean) ** 2))


def test_wiener_improves_snr_with_gap_noise_estimate():
    # Catches: noise PSD not used (gain 1 everywhere -> +0 dB). The in-band "speech" here is
    # broadband noise at about +6 dB local SNR, so the decision-directed filter (alpha 0.98) gains
    # only about +2.3 dB, mostly out of band and in the pauses; the noise-only test pins the floor.
    clean = 0.1 * speechlike(3 * FS)
    noise = 0.05 * np.random.default_rng(1).standard_normal(4 * FS)
    noisy, gap = clean + noise[:3 * FS], noise[3 * FS:]
    out = wiener_filter(noisy, gap, WC)
    assert snr_db(clean, out) > snr_db(clean, noisy) + 1.5


def test_wiener_noise_only_is_attenuated_to_about_the_floor():
    noise = 0.05 * np.random.default_rng(2).standard_normal(4 * FS)
    out = wiener_filter(noise[:3 * FS], noise[3 * FS:], WC)
    att = 20 * np.log10(np.std(out) / np.std(noise[:3 * FS]))
    assert -24 < att < -10                  # floor is -20 dB amplitude; never below it by much


def test_wiener_keeps_length_and_silent_gap_is_safe():
    x = 0.1 * speechlike(FS + 37)
    out = wiener_filter(x, np.zeros(4000), WC)
    assert out.shape == x.shape and np.all(np.isfinite(out))
    assert np.allclose(out, x, atol=1e-3)   # no noise estimate -> (nearly) pass-through


def test_peak_guard_only_scales_when_needed():
    x = np.array([0.5, -1.4, 0.2])
    np.testing.assert_allclose(peak_guard(x, 0.99), x * 0.99 / 1.4)
    y = np.array([0.5, -0.9])
    assert peak_guard(y, 0.99) is y


# --- run_method on a tiny fake split ----------------------------------------------------------

def make_split(tmp, n=3):
    d = tmp / "data" / "test_seen"
    d.mkdir(parents=True)
    rows = []
    for k in range(n):
        i = f"u{k}_snr+0"
        rx = np.stack([0.1 * speechlike(FS + 100 * k, seed=k) + 0.01 * c for c in range(4)], axis=1)
        sf.write(d / f"{i}_rx.flac", rx, FS, subtype="PCM_16")
        sf.write(d / f"{i}_gap.flac", 0.01 * np.random.default_rng(k).standard_normal((3000, 4)), FS, subtype="PCM_16")
        rows.append({"id": i, "rx_path": f"{i}_rx.flac", "gap_path": f"{i}_gap.flac"})
    with open(d / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return tmp / "data", rows


def test_raw_is_hydrophone_0_and_resumes(tmp_path):
    from baselines import run_method
    data, rows = make_split(tmp_path)
    out = tmp_path / "outputs"
    assert run_method("raw", "test_seen", CFG, data, out) == 3
    for r in rows:
        y, fs = sf.read(out / "raw" / "test_seen" / f"{r['id']}.flac")
        x, _ = sf.read(data / "test_seen" / r["rx_path"])
        assert fs == FS and y.ndim == 1
        np.testing.assert_array_equal(y, x[:, 0])          # hydrophone 0, bit-exact through PCM_16
    assert run_method("raw", "test_seen", CFG, data, out) == 0  # resume: nothing to redo
    assert run_method("raw", "test_seen", CFG, data, out, force=True) == 3


def test_wiener_method_writes_same_length_outputs(tmp_path):
    from baselines import run_method
    data, rows = make_split(tmp_path)
    run_method("wiener", "test_seen", CFG, data, tmp_path / "outputs")
    for r in rows:
        y, _ = sf.read(tmp_path / "outputs" / "wiener" / "test_seen" / f"{r['id']}.flac")
        x, _ = sf.read(data / "test_seen" / r["rx_path"])
        assert y.shape == (len(x),)


needs_dns64 = pytest.mark.skipif(not list(Path.home().glob(".cache/torch/hub/checkpoints/dns64-*.th")),
                                 reason="dns64 weights not downloaded")


@needs_dns64
def test_demucs_zeroshot_keeps_length_for_odd_sizes(tmp_path):
    # Demucs pads to a valid length internally; outputs must still match the input sample for sample.
    from baselines import run_method
    data, rows = make_split(tmp_path)
    run_method("demucs_zeroshot", "test_seen", CFG, data, tmp_path / "outputs")
    for r in rows:
        y, fs = sf.read(tmp_path / "outputs" / "demucs_zeroshot" / "test_seen" / f"{r['id']}.flac")
        x, _ = sf.read(data / "test_seen" / r["rx_path"])
        assert fs == FS and y.shape == (len(x),) and np.all(np.isfinite(y))
        assert np.max(np.abs(y)) <= 0.99 + 1e-4


@needs_dns64
@pytest.mark.parametrize("method", ["demucs_ft_wer", "demucs_ft_loss", "demucs_ft_run1", "demucs_asr"])
def test_demucs_finetuned_loads_the_checkpoint(tmp_path, method):
    # Catches: falling back to the released weights instead of train.checkpoints/best.pt. A dns64
    # whose last decoder layer is zeroed outputs silence; the released model does not.
    import copy
    import torch
    from denoiser import pretrained
    import baselines
    model = pretrained.dns64()
    for p in model.decoder[-1].parameters():
        torch.nn.init.zeros_(p)
    cfg = copy.deepcopy(CFG)
    ck = tmp_path / "ck" / method / "w.pt"
    ck.parent.mkdir(parents=True)
    torch.save({"model": model.state_dict(), "epoch": 1}, ck)
    cfg["baselines"]["finetuned"] = {method: str(ck)}
    baselines._DEMUCS.clear()
    data, rows = make_split(tmp_path)
    baselines.run_method(method, "test_seen", cfg, data, tmp_path / "outputs")
    y, _ = sf.read(tmp_path / "outputs" / method / "test_seen" / f"{rows[0]['id']}.flac")
    assert np.max(np.abs(y)) == 0.0
    baselines._DEMUCS.clear()


@needs_dns64
def test_finetuned_output_is_levelled_to_the_input(tmp_path):
    # Fine-tuned models are run level-tied: output RMS = input RMS (before the PCM_16 peak guard).
    import copy
    import torch
    from denoiser import pretrained
    import baselines
    ck = tmp_path / "w.pt"
    m = pretrained.dns64()
    with torch.no_grad():
        for p in m.decoder[-1].parameters():
            p.mul_(30.0)                                     # a checkpoint whose output is ~30 dB hot
    torch.save({"model": m.state_dict(), "epoch": 1}, ck)
    cfg = copy.deepcopy(CFG)
    cfg["baselines"]["finetuned"] = {"demucs_ft_run1": str(ck)}
    baselines._DEMUCS.clear()
    x = 0.02 * speechlike(FS)
    y = baselines.enhance("demucs_ft_run1", x, None, cfg)
    baselines._DEMUCS.clear()
    assert np.sqrt(np.mean(y ** 2)) == pytest.approx(np.sqrt(np.mean(x ** 2)), rel=1e-3)


# --- P1b: FiLM methods and the mismatched-gap control ----------------------------------------

def test_mismatch_donors_differ_in_utt_and_are_deterministic():
    from baselines import mismatch_donors
    meta = [{"id": f"u{u}_snr+{s}", "utt_id": f"u{u}"} for u in range(6) for s in (0, 5, 10, 20)]
    utt = {m["id"]: m["utt_id"] for m in meta}
    d = mismatch_donors(meta, 7)
    assert sorted(d) == sorted(utt) and all(utt[i] != utt[j] for i, j in d.items())
    assert d == mismatch_donors(meta, 7) and d != mismatch_donors(meta, 8)


@needs_dns64
def test_film_methods_use_own_vs_donor_gap(tmp_path):
    # Catches: the gap not reaching the model, or the mismatch run silently using the own gap.
    import copy
    import torch
    import baselines
    from src.film import film_model
    m = film_model(CFG)
    with torch.no_grad():
        for lin in m.gamma:
            lin.weight.normal_(0, 0.3)
    ck = tmp_path / "w.pt"
    torch.save({"model": m.state_dict(), "epoch": 1}, ck)
    cfg = copy.deepcopy(CFG)
    cfg["baselines"]["finetuned"] = {"demucs_film_noise": str(ck), "demucs_film_noise_mismatch": str(ck)}
    data, rows = make_split(tmp_path)
    out = tmp_path / "outputs"
    for method in ("demucs_film_noise", "demucs_film_noise_mismatch"):
        baselines._DEMUCS.clear()
        assert baselines.run_method(method, "test_seen", cfg, data, out) == 3
    baselines._DEMUCS.clear()
    a, _ = sf.read(out / "demucs_film_noise" / "test_seen" / f"{rows[0]['id']}.flac")
    b, _ = sf.read(out / "demucs_film_noise_mismatch" / "test_seen" / f"{rows[0]['id']}.flac")
    assert a.shape == b.shape and np.abs(a - b).max() > 1e-3
    donors = list(csv.DictReader(open(out / "demucs_film_noise_mismatch" / "test_seen" / "donors.csv")))
    assert len(donors) == 3 and all(r["id"] != r["donor_id"] for r in donors)


# --- P3a scoring: 4-channel demucs_m4, hydrophone k, delay-and-sum ----------------------------

def test_raw_hk_is_hydrophone_k(tmp_path):
    from baselines import run_method
    data, rows = make_split(tmp_path)
    run_method("raw_h2", "test_seen", CFG, data, tmp_path / "outputs")
    y, _ = sf.read(tmp_path / "outputs" / "raw_h2" / "test_seen" / f"{rows[0]['id']}.flac")
    x, _ = sf.read(data / "test_seen" / rows[0]["rx_path"])
    np.testing.assert_array_equal(y, x[:, 2])


def _analytic_copies(lags, phases, n=3 * FS):
    from scipy.signal import hilbert
    a = hilbert(0.1 * speechlike(n + 200, seed=4))
    chans = [np.real(np.roll(a, l) * np.exp(1j * p))[100:100 + n] for l, p in zip(lags, phases)]
    return np.stack(chans, axis=1)


def test_das_identical_channels_returns_input():
    from src.enhance import delay_and_sum
    x = np.repeat(0.1 * speechlike(2 * FS)[:, None], 4, axis=1)
    np.testing.assert_allclose(delay_and_sum(x, FS, CFG["baselines"]["das"]), x[:, 0], atol=1e-6)


def test_das_recovers_lagged_phase_rotated_copies():
    from src.enhance import delay_and_sum
    x = _analytic_copies([0, 7, -12, 25], [0, 1.0, 2.5, -2.0])
    y = delay_and_sum(x, FS, CFG["baselines"]["das"])
    assert y.shape == (len(x),)
    core = slice(400, -400)
    assert np.corrcoef(y[core], x[core, 0])[0, 1] > 0.99
    plain = x.mean(axis=1)                                    # unaligned sum partly cancels
    assert np.corrcoef(plain[core], x[core, 0])[0, 1] < 0.9


@needs_dns64
def test_demucs_m4_feeds_all_four_channels(tmp_path):
    import copy
    import torch
    from denoiser import pretrained
    import baselines
    from train_demucs import widen_first_conv
    ck = tmp_path / "m4.pt"
    torch.save({"model": widen_first_conv(pretrained.dns64(), 4).state_dict(), "epoch": 1}, ck)
    cfg = copy.deepcopy(CFG)
    cfg["baselines"]["finetuned"] = {"demucs_m4": str(ck)}
    data, rows = make_split(tmp_path)
    out = tmp_path / "outputs"
    baselines._DEMUCS.clear()
    baselines.run_method("demucs_m4", "test_seen", cfg, data, out)
    y0, _ = sf.read(out / "demucs_m4" / "test_seen" / f"{rows[0]['id']}.flac")
    x, _ = sf.read(data / "test_seen" / rows[0]["rx_path"])
    assert y0.shape == (len(x),)
    x[:, 3] = 0.3 * np.random.default_rng(9).standard_normal(len(x))   # change only hydrophone 3
    sf.write(data / "test_seen" / rows[0]["rx_path"], x, FS, subtype="PCM_16")
    baselines.run_method("demucs_m4", "test_seen", cfg, data, out, force=True)
    baselines._DEMUCS.clear()
    y1, _ = sf.read(out / "demucs_m4" / "test_seen" / f"{rows[0]['id']}.flac")
    assert np.abs(y1 - y0).max() > 1e-3


# --- demucs_m4_aligned: per-utterance lag + complex phase alignment onto hydrophone 0 ----------

def test_align_channels_recovers_lag_phase_and_sign_flip():
    from src.enhance import align_channels
    x = _analytic_copies([0, 7, -12, 25], [0, np.pi, 2.5, -np.pi + 0.2])
    al = align_channels(x, FS, CFG["baselines"]["align"])
    assert al.shape == x.shape
    core = slice(400, -400)
    np.testing.assert_array_equal(al[:, 0], x[:, 0])
    for k in range(1, 4):
        assert np.corrcoef(al[core, k], x[core, 0])[0, 1] > 0.99


def test_align_channels_identical_is_identity():
    from src.enhance import align_channels
    x = np.repeat(0.1 * speechlike(FS)[:, None], 4, axis=1)
    np.testing.assert_allclose(align_channels(x, FS, CFG["baselines"]["align"]), x, atol=1e-6)


def test_das_handles_alternating_polarity():
    from src.enhance import delay_and_sum
    x = _analytic_copies([0, 0, 0, 0], [0, np.pi, 0, np.pi])          # black-array pattern
    y = delay_and_sum(x, FS, CFG["baselines"]["das"])
    core = slice(400, -400)
    assert np.corrcoef(y[core], x[core, 0])[0, 1] > 0.99 and np.std(y[core]) > 0.9 * np.std(x[core, 0])


@needs_dns64
def test_demucs_m4_aligned_is_invariant_to_channel_polarity(tmp_path):
    import copy
    import torch
    from denoiser import pretrained
    import baselines
    from train_demucs import widen_first_conv
    ck = tmp_path / "m4.pt"
    torch.save({"model": widen_first_conv(pretrained.dns64(), 4).state_dict(), "epoch": 1}, ck)
    cfg = copy.deepcopy(CFG)
    cfg["baselines"]["finetuned"] = {"demucs_m4_aligned": str(ck)}
    data, rows = make_split(tmp_path)
    out = tmp_path / "outputs"
    baselines._DEMUCS.clear()
    baselines.run_method("demucs_m4_aligned", "test_seen", cfg, data, out)
    y0, _ = sf.read(out / "demucs_m4_aligned" / "test_seen" / f"{rows[0]['id']}.flac")
    p = data / "test_seen" / rows[0]["rx_path"]
    x, _ = sf.read(p)
    x[:, 1] *= -1
    x[:, 3] *= -1
    sf.write(p, x, FS, subtype="PCM_16")
    baselines.run_method("demucs_m4_aligned", "test_seen", cfg, data, out, force=True)
    baselines._DEMUCS.clear()
    y1, _ = sf.read(out / "demucs_m4_aligned" / "test_seen" / f"{rows[0]['id']}.flac")
    assert np.abs(y1 - y0).max() < 2e-3
