"""Cross-page analysis: table continuation detection and header/footer dedup."""

from __future__ import annotations

import numpy as np
from PIL import Image

from .models import Block, BlockType, Document


def analyze_cross_page(doc: Document) -> None:
    """Run cross-page analysis on a document (in-place).

    1. Detect tables that continue across page boundaries.
    2. Deduplicate repeated headers and footers.

    Args:
        doc: Document with all pages and blocks populated.
    """
    if len(doc.pages) < 2:
        return

    _detect_continued_tables(doc)
    _deduplicate_headers_footers(doc)


def _detect_continued_tables(doc: Document) -> None:
    """Detect tables that span across consecutive pages.

    A table is considered continued if:
    - Page N ends with a TABLE block near the bottom edge (within 15% of page height)
    - Page N+1 starts with a TABLE block near the top edge (within 15% of page height)
    - Both tables have similar width (within 20% tolerance)

    Marks continuation blocks with metadata: continuation_of = page_num.
    """
    for i in range(len(doc.pages) - 1):
        page_curr = doc.pages[i]
        page_next = doc.pages[i + 1]

        # Find table blocks near bottom of current page
        bottom_tables = [
            b for b in page_curr.blocks
            if b.block_type == BlockType.TABLE
            and b.bbox.y2 > page_curr.height * 0.85
        ]

        # Find table blocks near top of next page
        top_tables = [
            b for b in page_next.blocks
            if b.block_type == BlockType.TABLE
            and b.bbox.y1 < page_next.height * 0.15
        ]

        if not bottom_tables or not top_tables:
            continue

        # Check width similarity between the bottom-most and top-most tables
        bottom_table = max(bottom_tables, key=lambda b: b.bbox.y2)
        top_table = min(top_tables, key=lambda b: b.bbox.y1)

        w1 = bottom_table.bbox.width
        w2 = top_table.bbox.width

        if w1 == 0 or w2 == 0:
            continue

        width_ratio = min(w1, w2) / max(w1, w2)
        if width_ratio < 0.8:
            continue

        # Also check x-alignment
        x_diff = abs(bottom_table.bbox.x1 - top_table.bbox.x1)
        if x_diff > page_curr.width * 0.1:
            continue

        # Mark as continuation
        top_table.metadata["continuation_of"] = page_curr.page_num
        bottom_table.metadata["continues_to"] = page_next.page_num

        # Also check grid structure similarity if available
        grid1 = bottom_table.metadata.get("grid", {})
        grid2 = top_table.metadata.get("grid", {})
        v1 = grid1.get("v_lines", [])
        v2 = grid2.get("v_lines", [])

        if v1 and v2 and len(v1) == len(v2):
            # Same number of columns — strong confirmation
            top_table.metadata["continuation_confirmed"] = True


def _deduplicate_headers_footers(doc: Document) -> None:
    """Mark duplicate headers and footers across pages.

    Compares HEADER/FOOTER blocks across pages by image similarity.
    If a block appears on 50%+ of pages, mark duplicates (keep first only).
    """
    header_blocks: list[tuple[int, Block]] = []  # (page_idx, block)
    footer_blocks: list[tuple[int, Block]] = []

    for pi, page in enumerate(doc.pages):
        for block in page.blocks:
            if block.block_type == BlockType.HEADER:
                header_blocks.append((pi, block))
            elif block.block_type == BlockType.FOOTER:
                footer_blocks.append((pi, block))

    _mark_duplicates(header_blocks, len(doc.pages))
    _mark_duplicates(footer_blocks, len(doc.pages))


def _mark_duplicates(
    blocks: list[tuple[int, Block]],
    total_pages: int,
    similarity_threshold: float = 0.90,
    min_occurrence_ratio: float = 0.5,
) -> None:
    """Mark duplicate blocks based on image similarity.

    Groups similar blocks and marks all but the first as duplicate.
    """
    if len(blocks) < 2:
        return

    # Load block images as grayscale thumbnails for comparison
    thumbnails: list[tuple[int, Block, np.ndarray | None]] = []
    for pi, block in blocks:
        thumb = _load_thumbnail(block)
        thumbnails.append((pi, block, thumb))

    # Group by similarity
    groups: list[list[tuple[int, Block]]] = []
    used = [False] * len(thumbnails)

    for i in range(len(thumbnails)):
        if used[i]:
            continue
        pi_i, block_i, thumb_i = thumbnails[i]
        if thumb_i is None:
            continue

        group = [(pi_i, block_i)]
        used[i] = True

        for j in range(i + 1, len(thumbnails)):
            if used[j]:
                continue
            _, block_j, thumb_j = thumbnails[j]
            if thumb_j is None:
                continue

            sim = _image_similarity(thumb_i, thumb_j)
            if sim >= similarity_threshold:
                group.append((thumbnails[j][0], block_j))
                used[j] = True

        groups.append(group)

    # Mark duplicates in groups that appear on enough pages
    for group in groups:
        if len(group) / total_pages < min_occurrence_ratio:
            continue

        # Keep first occurrence, mark rest as duplicates
        for pi, block in group[1:]:
            block.metadata["is_duplicate"] = True


def _load_thumbnail(block: Block, size: int = 64) -> np.ndarray | None:
    """Load block image as a small grayscale thumbnail for comparison."""
    if block.image_path is None or not block.image_path.exists():
        return None
    try:
        img = Image.open(block.image_path).convert("L")
        img = img.resize((size, size), Image.Resampling.LANCZOS)
        return np.array(img, dtype=np.float32) / 255.0
    except Exception:
        return None


def _image_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute normalized cross-correlation between two images."""
    a_norm = a - a.mean()
    b_norm = b - b.mean()
    denom = np.sqrt(np.sum(a_norm ** 2) * np.sum(b_norm ** 2))
    if denom == 0:
        return 1.0  # Both constant → considered identical
    return float(np.sum(a_norm * b_norm) / denom)
