"""Download the UCI 'Diabetes 130-US hospitals' dataset into data/raw/.

This is the fully open, no-credentialing dataset used to build and validate the
pipeline end to end while MIMIC-IV access is pending. It contains ~101,766
hospital encounters with a readmission label.

Run:
    python -m src.data.download_uci
"""
from __future__ import annotations

import io
import sys
import urllib.request
import zipfile

from src.config import RAW_DIR

# UCI ML Repository, dataset id 296. Static zip endpoint (no dependency needed).
UCI_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)


def download() -> None:
    dest = RAW_DIR / "uci_diabetes"
    dest.mkdir(parents=True, exist_ok=True)

    print(f"Downloading UCI Diabetes 130 dataset from:\n  {UCI_ZIP_URL}")
    req = urllib.request.Request(UCI_ZIP_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        blob = resp.read()

    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        zf.extractall(dest)
        names = zf.namelist()

    print(f"Extracted {len(names)} file(s) to {dest}:")
    for n in sorted(names):
        print(f"  - {n}")


if __name__ == "__main__":
    try:
        download()
    except Exception as exc:  # noqa: BLE001 - surface any network/zip error clearly
        print(f"Download failed: {exc}", file=sys.stderr)
        sys.exit(1)
