"""Downloads the real datasets into data/raw (git-ignored). Only text and labels: about 60 MB.

    CUAD v1   510 commercial contracts, expert-labeled clause spans      CC BY 4.0
    CORD v2   1,000 scanned receipts, OCR words and field labels         CC BY 4.0
    MTSamples medical transcription samples, used as clinical page text  CC0 (as published on Kaggle)

Run: python scripts/fetch_data.py   (no account or key needed)
"""

from __future__ import annotations

import hashlib
import io
import json
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
MTSAMPLES_URL = "https://www.kaggle.com/api/v1/datasets/download/tboyle10/medicaltranscriptions"
CUAD_URL = "https://huggingface.co/datasets/theatticusproject/cuad/resolve/main/CUAD_v1/CUAD_v1.json"


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "casetune/0.1"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                data: bytes = response.read()
            return data
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503) or attempt == 5:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def cuad() -> Path:
    out = RAW / "cuad" / "CUAD_v1.json"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(_get(CUAD_URL))
    return out


def cord() -> Path:
    """Reads only the label column of the parquet files, so the images are never downloaded."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    folder = RAW / "cord"
    folder.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()
    for split in ("train", "validation", "test"):
        out = folder / f"{split}.jsonl"
        if out.exists():
            continue
        rows: list[str] = []
        for shard in sorted(fs.glob(f"datasets/naver-clova-ix/cord-v2/data/{split}-*.parquet")):
            with fs.open(shard, "rb") as f:
                rows += pq.ParquetFile(f).read(columns=["ground_truth"]).column(0).to_pylist()
        out.write_text("".join(json.dumps(json.loads(r)) + "\n" for r in rows), encoding="utf-8")
    return folder


def mtsamples() -> Path:
    """Public Kaggle datasets download without an account."""
    out = RAW / "mtsamples" / "mtsamples.csv"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(_get(MTSAMPLES_URL))) as archive:
            out.write_bytes(archive.read("mtsamples.csv"))
    return out


if __name__ == "__main__":
    for fetch in (cuad, cord, mtsamples):
        path = fetch()
        files = [path] if path.is_file() else sorted(path.iterdir())
        for f in files:
            if not f.name.startswith("."):
                digest = hashlib.sha256(f.read_bytes()).hexdigest()[:16]
                print(f"{f.relative_to(RAW)}  {f.stat().st_size / 1e6:.1f} MB  sha256:{digest}")
