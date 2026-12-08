"""Turns a share of document sources into real scans: render, degrade like an office scanner or fax, OCR.

Rendering and degradation come from ClearCase's generator and OCR settings match ClearCase's reader, so the
model trains on the same kind of text it will see inside the app. Run: `python -m casetune.gen.ocr --out data/units`.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

from ..metrics import quote_found
from ..schema import FIELDS, Item, Unit
from ..values import quote_supports
from .build import read, write

CLEARCASE = Path(__file__).resolve().parents[3] / "vendor" / "ClearCase" / "backend"
OCR_DPI = 200
FAX_SHARE = 0.25


def relabel(unit: Unit, ocr_text: str) -> Unit:
    """Move each gold quote onto the OCR text. Items whose value did not survive become `unreadable`."""
    lines = ocr_text.splitlines()
    windows = [" ".join(lines[i : i + n]) for n in (1, 2, 3) for i in range(len(lines) - n + 1)]
    kept: list[Item] = []
    lost: list[Item] = []
    for item in unit.gold:
        kind = FIELDS[item.field][0]
        usable = [w for w in windows if quote_supports(kind, item.value, w) and quote_found(w, ocr_text)]
        if usable:
            best = max(usable, key=lambda w: (fuzz.ratio(w.lower(), item.quote.lower()), -len(w)))
            kept.append(replace(item, quote=best))
        else:
            lost.append(item)
    return replace(unit, text=ocr_text, gold=kept, unreadable=lost, scan=True)


def _page_spec(text: str) -> dict[str, Any]:
    from casegen.layout import DocBuilder

    builder = DocBuilder("d", "d.pdf", "f", "2026-01-01", scan=True)
    title, *body = text.splitlines()
    builder.add(title, "title")
    for line in body:
        builder.add(line, space_before=3.0)
    page: dict[str, Any] = builder.pages[0]  # a source is one page; overflow would be a different source
    return page


class Scanner:
    def __init__(self) -> None:
        sys.path.insert(0, str(CLEARCASE))
        from rapidocr_onnxruntime import RapidOCR

        self.engine = RapidOCR()

    def read(self, text: str, seed: int, fax: bool) -> str:
        import cv2
        import numpy as np
        from casegen.render import _scan_image

        jpg = _scan_image(_page_spec(text), seed, fax=fax)
        image = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_GRAYSCALE)
        assert image is not None
        scale = OCR_DPI / 150
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        result, _ = self.engine(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), use_cls=False)
        boxes = [(min(p[1] for p in box), min(p[0] for p in box), line) for box, line, _ in result or []]
        boxes.sort(key=lambda b: (round(b[0] / (6 * OCR_DPI / 72)), b[1]))
        return "\n".join(line for _, _, line in boxes)


def apply(units: list[Unit], scanner: Scanner) -> list[Unit]:
    out = []
    for n, unit in enumerate(units, 1):
        if unit.scan:
            seed = int(hashlib.sha256(unit.unit_id.encode()).hexdigest()[:8], 16)
            out.append(relabel(unit, scanner.read(unit.text, seed, fax=seed % 100 < FAX_SHARE * 100)))
        else:
            out.append(unit)
        if n % 250 == 0:
            print(f"  {n}/{len(units)}", flush=True)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/units"))
    ap.add_argument("--limit", type=int, help="only the first N sources of each split")
    args = ap.parse_args(argv)
    scanner = Scanner()
    for path in sorted(args.out.glob("*.jsonl")):
        if path.stem.startswith(("receipts", "contracts")):
            continue
        units = apply(read(path)[: args.limit], scanner)
        write(units, path)
        scans = [u for u in units if u.scan]
        lost = sum(len(u.unreadable) for u in scans)
        print(f"{path.stem}: {len(scans)} scans, {lost} items unreadable after OCR")


if __name__ == "__main__":
    main()
