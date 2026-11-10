"""Step 1: inventory every channel file -> results/channels.csv.

Default: scan the local channel directory (config paths.channels).
--remote: read only the HDF5 metadata of each file in the Zenodo record over
HTTP range requests (no full download). Used because the full record is ~28 GB.

Usable = bandwidth >= channels.min_bandwidth_hz AND hydrophones >= channels.M
AND a noise model with >= M elements exists for the channel's family.
"""

import argparse
import csv
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import h5py
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uwa_channels import load_channel, load_noise  # noqa: E402

from src.channel import channel_info, noise_info  # noqa: E402
from src.remote import HTTPRangeFile  # noqa: E402

NOISE_RE = re.compile(r"_noise(_\d+)?$")


def family(stem):
    return re.sub(r"(_noise)?(_\d+)?$", "", stem)


def open_any(source, loader):
    """source = local Path or remote URL. Returns (opened mapping, closer)."""
    if isinstance(source, Path):
        obj = loader(source)
        return obj, getattr(obj, "close", lambda: None)
    fobj = HTTPRangeFile(source, block_size=CFG_REMOTE["block_size"])
    try:
        f = h5py.File(fobj, "r")
    except OSError:
        # MAT v5 (not HDF5) cannot be read by range: must be downloaded.
        raise RuntimeError("not HDF5 (MAT v5); download the file to inventory it")
    return f, f.close


def list_sources(cfg, remote):
    if remote:
        rec = cfg["inventory"]["zenodo_record"]
        with urllib.request.urlopen(f"https://zenodo.org/api/records/{rec}") as r:
            files = json.load(r)["files"]
        return {Path(f["key"]).stem: f["links"]["self"] for f in files if f["key"].endswith(".mat")}
    d = ROOT / cfg["paths"]["channels"]
    return {p.stem: p for p in sorted(d.glob("*.mat"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=ROOT / "configs/data.yaml")
    ap.add_argument("--remote", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    global CFG_REMOTE
    CFG_REMOTE = cfg["inventory"]
    M = cfg["channels"]["M"]
    bmin = cfg["channels"]["min_bandwidth_hz"]
    mobility = cfg["inventory"]["mobility"]

    sources = list_sources(cfg, args.remote)
    noise_src = {s: v for s, v in sources.items() if NOISE_RE.search(s)}
    chan_src = {s: v for s, v in sources.items() if not NOISE_RE.search(s)}
    print(f"{len(chan_src)} channel files, {len(noise_src)} noise files "
          f"({'remote' if args.remote else 'local'})")

    # Noise models first (small); grouped by family.
    noises = {}
    for stem, src in sorted(noise_src.items()):
        if not args.remote:
            n = load_noise(src)
        else:
            try:
                n, _ = open_any(src, load_noise)
            except RuntimeError:
                local = ROOT / cfg["paths"]["channels"] / f"{stem}.mat"
                n = load_noise(local)  # v5 noise files are tiny; use local copy
        noises.setdefault(family(stem), []).append({"noise_file": stem, **noise_info(n)})

    rows = []
    for stem, src in sorted(chan_src.items()):
        t0 = time.time()
        try:
            ch, close = open_any(src, load_channel)
            info = channel_info(ch, cfg["channels"]["default_nsd"])
            close()
        except Exception as e:  # report, don't crash the inventory
            print(f"  {stem:12s} ERROR: {e}")
            rows.append({"channel": stem, "family": family(stem), "error": str(e)})
            continue
        fam = family(stem)
        # Candidate noise models: same family and fc, enough elements for this file.
        cands = [n for n in noises.get(fam, [])
                 if abs(n["noise_fc_hz"] - info["fc_hz"]) < 1
                 and n["noise_M"] == info["n_hydrophones"]]
        row = {
            "channel": stem,
            "family": fam,
            "mobility": mobility.get(fam, "unknown"),
            **info,
            "noise_files": ";".join(n["noise_file"] for n in cands),
            "noise_alpha": ";".join(f"{n['noise_alpha']:g}" for n in cands),
        }
        reasons = []
        if info["bandwidth_hz"] < bmin:
            reasons.append(f"B<{bmin:g}")
        if info["n_hydrophones"] < M:
            reasons.append(f"M<{M}")
        if not cands:
            reasons.append("no matching noise model")
        row["usable"] = not reasons
        row["reject_reason"] = ";".join(reasons)
        rows.append(row)
        print(f"  {stem:12s} fc={info['fc_hz']/1e3:6.2f} kHz  B={info['bandwidth_hz']/1e3:6.3f} kHz  "
              f"M={info['n_hydrophones']:3d}  T={info['duration_s']:7.1f} s  "
              f"noise=[{row['noise_files']}]  {'USABLE' if row['usable'] else 'no: ' + row['reject_reason']}"
              f"  ({time.time()-t0:.0f}s)", flush=True)

    out = Path(args.out) if args.out else ROOT / cfg["paths"]["results"] / "channels.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    ok = [r for r in rows if r.get("usable")]
    print(f"\nWrote {out}: {len(rows)} channels, {len(ok)} usable "
          f"(B >= {bmin:g} Hz, hydrophones >= {M}, matching noise model)")
    for r in ok:
        print(f"  {r['channel']:12s} {r['band_lo_hz']/1e3:.2f}-{r['band_hi_hz']/1e3:.2f} kHz, "
              f"M={r['n_hydrophones']}, {r['duration_s']:.0f} s, {r['mobility']}")


if __name__ == "__main__":
    main()
