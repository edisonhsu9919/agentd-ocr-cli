"""Attach PDF text-layer content to layout blocks."""

from __future__ import annotations

from collections import defaultdict

from .models import BBox, Block, BlockType, Document
from .paragraph import recover_paragraphs
from .pdf_text import PdfTextSpan


TEXT_LAYER_BLOCK_TYPES = {
    BlockType.TEXT,
    BlockType.TITLE,
    BlockType.CAPTION,
    BlockType.REFERENCE,
}
SPECIAL_VLM_TYPES = {
    BlockType.TABLE,
    BlockType.TABLE_CELL,
    BlockType.IMAGE,
    BlockType.FORMULA,
    BlockType.QRCODE,
}


def attach_pdf_text_to_blocks(
    doc: Document,
    pdf_text: dict[int, list[PdfTextSpan]],
    *,
    min_line_overlap: float = 0.55,
    min_text_coverage: float = 0.15,
) -> None:
    """Assign text spans to layout blocks and fill suitable block content."""
    pdf_text_blocks = 0
    for page in doc.pages:
        spans = pdf_text.get(page.page_num, [])
        page.metadata["text_layer_available"] = bool(spans)
        assignments: dict[int, list[PdfTextSpan]] = defaultdict(list)
        for span in spans:
            block = _best_block_for_span(page.blocks, span, min_overlap=min_line_overlap)
            if block is not None:
                assignments[id(block)].append(span)

        for block in page.blocks:
            block_spans = assignments.get(id(block), [])
            if not block_spans:
                block.metadata.setdefault("content_source", "pending")
                if block.block_type in {BlockType.TEXT, BlockType.TITLE, BlockType.CAPTION} and spans:
                    block.metadata["vlm_reason"] = "no_spans"
                continue
            lines = _group_spans_into_lines(block_spans)
            coverage = _text_coverage(block, block_spans)
            block.metadata["text_coverage"] = round(coverage, 4)
            block.metadata["text_span_count"] = len(block_spans)
            if _can_use_pdf_text(block, coverage, min_text_coverage=min_text_coverage):
                paragraphs = recover_paragraphs(lines)
                block.content = "\n\n".join(paragraphs).strip()
                block.metadata["content_source"] = "pdf_text"
                pdf_text_blocks += 1
            else:
                block.metadata.setdefault("content_source", "pending_vlm")
                block.metadata["vlm_reason"] = "low_coverage"

    doc.metadata["pdf_text_blocks"] = pdf_text_blocks


def select_blocks_for_vlm(doc: Document, *, mode: str = "hybrid") -> list[Block]:
    """Return blocks still needing VLM recognition for the selected mode."""
    blocks: list[Block] = []
    for page in doc.pages:
        for block in page.blocks:
            if block.block_type == BlockType.QRCODE:
                block.content = block.metadata.get("decoded", "")
                block.metadata["content_source"] = "qrcode"
                continue
            if mode == "text-first":
                if not block.content:
                    block.metadata.setdefault("content_source", "skipped")
                continue
            if block.metadata.get("suppressed") or block.metadata.get("is_duplicate"):
                continue
            if block.metadata.get("content_source") == "pdf_text":
                continue
            if block.block_type in {BlockType.HEADER, BlockType.FOOTER}:
                block.metadata.setdefault("content_source", "skipped_header_footer")
                continue
            if block.block_type in {BlockType.TEXT, BlockType.TITLE, BlockType.CAPTION}:
                block.metadata.setdefault("vlm_reason", "alignment_failed")
            blocks.append(block)
            block.metadata["content_source"] = _vlm_source_for_block(block)
    doc.metadata["vlm_selected_blocks"] = len(blocks)
    return blocks


def mark_unrecognized_blocks(doc: Document) -> None:
    for page in doc.pages:
        for block in page.blocks:
            if not block.content and block.metadata.get("content_source") in {"pending", "pending_vlm"}:
                block.metadata["content_source"] = "skipped"


def _best_block_for_span(blocks: list[Block], span: PdfTextSpan, *, min_overlap: float) -> Block | None:
    best: tuple[float, Block] | None = None
    for block in blocks:
        ratio = _intersection_area(span.bbox_px, block.bbox) / max(span.bbox_px.area, 1)
        if ratio < min_overlap:
            continue
        if best is None or ratio > best[0]:
            best = (ratio, block)
    return best[1] if best else None


def _intersection_area(a: BBox, b: BBox) -> float:
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)
    if x2 <= x1 or y2 <= y1:
        return 0
    return (x2 - x1) * (y2 - y1)


def _group_spans_into_lines(spans: list[PdfTextSpan]) -> list[list[PdfTextSpan]]:
    grouped: dict[tuple[int | None, int | None], list[PdfTextSpan]] = defaultdict(list)
    for span in spans:
        grouped[(span.block_no, span.line_no)].append(span)
    return [
        sorted(line, key=lambda span: span.bbox_px.x1)
        for line in sorted(grouped.values(), key=lambda line: (min(span.bbox_px.y1 for span in line), min(span.bbox_px.x1 for span in line)))
    ]


def _text_coverage(block: Block, spans: list[PdfTextSpan]) -> float:
    span_area = sum(_intersection_area(span.bbox_px, block.bbox) for span in spans)
    return min(1.0, span_area / max(block.bbox.area, 1))


def _can_use_pdf_text(block: Block, coverage: float, *, min_text_coverage: float) -> bool:
    if block.block_type in {BlockType.TITLE, BlockType.CAPTION}:
        return coverage >= min_text_coverage * 0.35 or int(block.metadata.get("text_span_count") or 0) > 0
    if block.block_type in TEXT_LAYER_BLOCK_TYPES:
        return coverage >= min_text_coverage * 0.6 or int(block.metadata.get("text_span_count") or 0) >= 2
    if block.block_type in {BlockType.UNKNOWN, BlockType.UNCOVERED}:
        return coverage >= min_text_coverage * 2
    return False


def _vlm_source_for_block(block: Block) -> str:
    if block.block_type == BlockType.TABLE:
        return "vlm_table"
    if block.block_type == BlockType.IMAGE:
        return "vlm_image"
    if block.block_type == BlockType.FORMULA:
        return "vlm_formula"
    return "vlm"
