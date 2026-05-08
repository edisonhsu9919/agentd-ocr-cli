"""Uncovered region detection: find page areas not covered by any detected block."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .models import Block, BlockType, BBox, Page


def detect_uncovered_regions(
    page: Page,
    blocks: list[Block],
    blocks_dir: Path,
    min_height: int = 25,
    min_width: int = 50,
) -> list[Block]:
    """Find significant page regions not covered by any detected block.

    Uses a strip-based approach:
    1. Collect all y-boundaries from block edges + page edges.
    2. For each horizontal strip between boundaries, check x-coverage.
    3. Uncovered x-ranges within strips become candidate blocks.

    Args:
        page: Page object with dimensions.
        blocks: Already detected blocks on this page.
        blocks_dir: Directory to save cropped uncovered region images.
        min_height: Minimum strip height in pixels to keep.
        min_width: Minimum region width in pixels to keep.

    Returns:
        List of UNCOVERED type blocks for significant undetected regions.
    """
    if page.width == 0 or page.height == 0:
        return []

    pw, ph = page.width, page.height

    # Collect y-boundaries (page edges + block top/bottom edges)
    y_cuts = sorted(set(
        [0, ph]
        + [max(0, int(b.bbox.y1)) for b in blocks]
        + [min(ph, int(b.bbox.y2)) for b in blocks]
    ))

    blocks_dir.mkdir(parents=True, exist_ok=True)
    img = Image.open(page.image_path)
    result: list[Block] = []
    region_idx = 0

    for i in range(len(y_cuts) - 1):
        strip_y1 = y_cuts[i]
        strip_y2 = y_cuts[i + 1]
        strip_h = strip_y2 - strip_y1

        if strip_h < min_height:
            continue

        # Find x-ranges NOT covered by any block in this strip
        covered_intervals = []
        for b in blocks:
            # Check vertical overlap with this strip
            by1 = int(b.bbox.y1)
            by2 = int(b.bbox.y2)
            if by1 < strip_y2 and by2 > strip_y1:
                covered_intervals.append((max(0, int(b.bbox.x1)), min(pw, int(b.bbox.x2))))

        uncovered_ranges = _subtract_intervals(0, pw, covered_intervals)

        for ux1, ux2 in uncovered_ranges:
            if ux2 - ux1 < min_width:
                continue

            # Crop and check if it has content
            cropped = img.crop((ux1, strip_y1, ux2, strip_y2))
            if _is_blank(cropped):
                continue

            region_path = blocks_dir / f"uncovered_{region_idx:04d}.png"
            cropped.save(str(region_path))
            region_idx += 1

            result.append(Block(
                index=0,
                block_type=BlockType.UNCOVERED,
                bbox=BBox(
                    x1=float(ux1), y1=float(strip_y1),
                    x2=float(ux2), y2=float(strip_y2),
                ),
                confidence=1.0,
                image_path=region_path,
            ))

    img.close()

    # Merge vertically adjacent uncovered regions with similar x-range
    result = _merge_adjacent(result, x_tolerance=20, y_gap=5, blocks_dir=blocks_dir, page_img_path=page.image_path)

    return result


def _subtract_intervals(
    start: int, end: int, covered: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Subtract covered intervals from [start, end] to get uncovered ranges."""
    if not covered:
        return [(start, end)]

    # Merge overlapping covered intervals
    sorted_cov = sorted(covered, key=lambda x: x[0])
    merged: list[tuple[int, int]] = [sorted_cov[0]]
    for s, e in sorted_cov[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    # Compute gaps
    gaps: list[tuple[int, int]] = []
    prev = start
    for s, e in merged:
        if s > prev:
            gaps.append((prev, s))
        prev = max(prev, e)
    if prev < end:
        gaps.append((prev, end))

    return gaps


def _merge_adjacent(
    blocks: list[Block],
    x_tolerance: int,
    y_gap: int,
    blocks_dir: Path,
    page_img_path: Path,
) -> list[Block]:
    """Merge vertically adjacent uncovered blocks with similar x-extent."""
    if len(blocks) <= 1:
        return blocks

    # Sort by y position
    blocks.sort(key=lambda b: b.bbox.y1)

    merged: list[Block] = [blocks[0]]
    for block in blocks[1:]:
        prev = merged[-1]
        # Check if adjacent and similar x-range
        y_adjacent = (block.bbox.y1 - prev.bbox.y2) <= y_gap
        x_similar = (
            abs(block.bbox.x1 - prev.bbox.x1) < x_tolerance
            and abs(block.bbox.x2 - prev.bbox.x2) < x_tolerance
        )
        if y_adjacent and x_similar:
            # Merge: extend prev bbox
            merged[-1] = Block(
                index=0,
                block_type=BlockType.UNCOVERED,
                bbox=BBox(
                    x1=min(prev.bbox.x1, block.bbox.x1),
                    y1=prev.bbox.y1,
                    x2=max(prev.bbox.x2, block.bbox.x2),
                    y2=block.bbox.y2,
                ),
                confidence=1.0,
                image_path=prev.image_path,  # Will re-crop below
            )
        else:
            merged.append(block)

    # Re-crop merged blocks
    img = Image.open(page_img_path)
    for i, block in enumerate(merged):
        cropped = img.crop((
            int(block.bbox.x1), int(block.bbox.y1),
            int(block.bbox.x2), int(block.bbox.y2),
        ))
        path = blocks_dir / f"uncovered_merged_{i:04d}.png"
        cropped.save(str(path))
        block.image_path = path
    img.close()

    return merged


def _is_blank(img: Image.Image, threshold: float = 0.97) -> bool:
    """Check if an image is nearly blank."""
    gray = img.convert("L")
    arr = np.array(gray)
    white_ratio = np.sum(arr > 230) / arr.size
    return white_ratio > threshold
