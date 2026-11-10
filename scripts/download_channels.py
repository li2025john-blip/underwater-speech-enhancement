"""Download channel/noise files from the Zenodo record into paths.channels.

Each file is fetched as parallel HTTP byte ranges (Zenodo throttles per
connection), reassembled, and verified against the record's md5 before being
moved into place. Existing verified files are skipped; nothing is overwritten.

    python scripts/download_channels.py black black_noise yellow_1 ...
"""

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def fetch_range(url, lo, hi, path, retries=5):
    for attempt in range(retries):
        try:
            have = path.stat().st_size if path.exists() else 0
            if have == hi - lo + 1:
                return
            req = urllib.request.Request(url, headers={"Range": f"bytes={lo + have}-{hi}"})
            with urllib.request.urlopen(req, timeout=60) as r, open(path, "ab") as f:
                if r.status != 206:
                    raise IOError(f"HTTP {r.status}")
                while chunk := r.read(1 << 16):
                    f.write(chunk)
            if path.stat().st_size == hi - lo + 1:
                return
        except Exception as e:  # retry with resume
            print(f"    retry {attempt + 1} {path.name}: {e}", flush=True)
            time.sleep(2 * (attempt + 1))
    raise IOError(f"failed {path}")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="+")
    ap.add_argument("--config", default=ROOT / "configs/data.yaml")
    ap.add_argument("--connections", type=int, default=None)
    ap.add_argument("--list", action="store_true", help="only print sizes")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    inv = cfg["inventory"]
    n_conn = args.connections or inv["download_connections"]
    out_dir = ROOT / cfg["paths"]["channels"]
    out_dir.mkdir(parents=True, exist_ok=True)

    with urllib.request.urlopen(f"https://zenodo.org/api/records/{inv['zenodo_record']}") as r:
        files = {Path(f["key"]).stem: f for f in json.load(r)["files"]}

    for stem in args.stems:
        if stem not in files:
            sys.exit(f"{stem} not in record")
        f = files[stem]
        size, want, url = f["size"], f["checksum"].split(":")[1], f["links"]["self"]
        dest = out_dir / f["key"]
        print(f"{f['key']:22s} {size / 1e6:8.1f} MB", flush=True)
        if args.list:
            continue
        if dest.exists():
            if md5(dest) == want:
                print("    already present, md5 ok")
                continue
            sys.exit(f"{dest} exists with wrong md5; not overwriting")

        parts_dir = out_dir / f".{f['key']}.parts"
        parts_dir.mkdir(exist_ok=True)
        step = -(-size // n_conn)
        ranges = [(i, lo, min(lo + step, size) - 1) for i, lo in enumerate(range(0, size, step))]
        t0 = time.time()
        with ThreadPoolExecutor(n_conn) as ex:
            list(ex.map(lambda r: fetch_range(url, r[1], r[2], parts_dir / f"{r[0]:03d}"), ranges))
        tmp = out_dir / f".{f['key']}.tmp"
        with open(tmp, "wb") as o:
            for i, _, _ in ranges:
                o.write((parts_dir / f"{i:03d}").read_bytes())
        got = md5(tmp)
        if got != want:
            sys.exit(f"    md5 mismatch for {stem}: {got} != {want} (parts kept in {parts_dir})")
        tmp.rename(dest)
        for p in parts_dir.iterdir():
            p.unlink()
        parts_dir.rmdir()
        dt = time.time() - t0
        print(f"    ok, md5 verified, {dt / 60:.1f} min ({size / dt / 1e3:.0f} kB/s)", flush=True)


if __name__ == "__main__":
    main()
