"""Download OpenSLR SLR79 kn_in_male (zip + line index) into dataset/raw/ and verify SHA-256.

Times the official site and its mirrors for a few seconds each and uses the fastest one (the others are
fallbacks); skips files that are already present with the right hash. Use on a new machine (e.g. the training GPU) instead of copying 840 MB by hand.

Usage:
    python src/research/data/download_openslr79.py
"""
from __future__ import annotations

import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.data.common import RAW_DIR, RAW_TSV_SHA256, RAW_ZIP_SHA256, sha256_of  # noqa: E402

MIRRORS = [
    "https://openslr.trmal.net/resources/79",
    "https://www.openslr.org/resources/79",
    "https://openslr.elda.org/resources/79",
    "https://openslr.magicdatatech.com/resources/79",
]
FILES = {"kn_in_male.zip": RAW_ZIP_SHA256, "line_index_male.tsv": RAW_TSV_SHA256}


def speed(base: str, name: str, seconds: float = 5.0) -> float:
    """Download speed in bytes/s, measured for a few seconds; 0 if the server does not answer."""
    req = urllib.request.Request(f"{base}/{name}", headers={"User-Agent": "dataset-downloader"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            start, done = time.monotonic(), 0
            while time.monotonic() - start < seconds:
                chunk = r.read1(1 << 16)
                if not chunk:
                    break
                done += len(chunk)
            return done / max(time.monotonic() - start, 1e-3)
    except Exception:  # noqa: BLE001
        return 0.0


def fastest_first(name: str) -> list[str]:
    speeds = {}
    for base in MIRRORS:  # one at a time, so they do not share the bandwidth
        speeds[base] = speed(base, name)
        print(f"  {speeds[base] / 1e6:6.2f} MB/s  {base}", flush=True)
    return sorted(MIRRORS, key=lambda b: -speeds[b])


def fetch(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "dataset-downloader"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    tmp.replace(dest)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, sha in FILES.items():
        dest = RAW_DIR / name
        if dest.exists() and sha256_of(dest) == sha:
            print(f"[ok] {name} already present")
            continue
        if name.endswith(".zip"):
            print("finding the fastest server")
        for base in fastest_first(name) if name.endswith(".zip") else MIRRORS:
            try:
                print(f"downloading {base}/{name}")
                fetch(f"{base}/{name}", dest)
            except Exception as e:  # noqa: BLE001
                print(f"  failed: {e}")
                continue
            if sha256_of(dest) == sha:
                print(f"[ok] {name} verified")
                break
            print("  SHA-256 mismatch, trying next mirror")
            dest.unlink(missing_ok=True)
        else:
            raise SystemExit(f"could not download a verified copy of {name}")


if __name__ == "__main__":
    main()
