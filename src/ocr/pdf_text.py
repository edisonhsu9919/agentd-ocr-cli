"""PDF text-layer extraction with centralized coordinate transforms."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fitz

from .models import BBox


@dataclass(frozen=True)
class PdfTextSpan:
    page_num: int
    text: str
    bbox_pdf: BBox
    bbox_px: BBox
    font: str | None = None
    font_size: float | None = None
    block_no: int | None = None
    line_no: int | None = None
    span_no: int | None = None


def pdf_bbox_to_px(bbox: tuple[float, float, float, float], *, page_rect: fitz.Rect, dpi: int) -> BBox:
    """Convert a PyMuPDF bbox to rendered pixel coordinates.

    PyMuPDF page text coordinates are expressed in PDF points. Rendering in
    `pdf_converter.py` uses a uniform zoom of `dpi / 72`, so keep the transform
    centralized here. Page rect offsets cover cropbox-origin shifts.
    """
    zoom = dpi / 72
    x1, y1, x2, y2 = bbox
    return BBox(
        x1=(x1 - page_rect.x0) * zoom,
        y1=(y1 - page_rect.y0) * zoom,
        x2=(x2 - page_rect.x0) * zoom,
        y2=(y2 - page_rect.y0) * zoom,
    )


def extract_pdf_text(pdf_path: Path, *, dpi: int = 200) -> dict[int, list[PdfTextSpan]]:
    """Extract text spans from a PDF text layer, keyed by 1-based page number."""
    result: dict[int, list[PdfTextSpan]] = {}
    doc = fitz.open(str(pdf_path))
    try:
        for page_index, page in enumerate(doc):
            page_num = page_index + 1
            spans: list[PdfTextSpan] = []
            text_dict: dict[str, Any] = page.get_text("dict")
            for block_no, block in enumerate(text_dict.get("blocks") or []):
                if block.get("type") != 0:
                    continue
                for line_no, line in enumerate(block.get("lines") or []):
                    for span_no, span in enumerate(line.get("spans") or []):
                        text = str(span.get("text") or "")
                        if not text.strip():
                            continue
                        bbox_raw = tuple(float(value) for value in span.get("bbox", (0, 0, 0, 0)))
                        if len(bbox_raw) != 4:
                            continue
                        spans.append(PdfTextSpan(
                            page_num=page_num,
                            text=text,
                            bbox_pdf=BBox(*bbox_raw),
                            bbox_px=pdf_bbox_to_px(bbox_raw, page_rect=page.rect, dpi=dpi),
                            font=span.get("font"),
                            font_size=float(span.get("size")) if span.get("size") is not None else None,
                            block_no=block_no,
                            line_no=line_no,
                            span_no=span_no,
                        ))
            result[page_num] = spans
    finally:
        doc.close()
    return result
