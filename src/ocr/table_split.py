"""Table structure analysis: split large tables into row strips for VLM processing.

Strategy:
- Small/medium tables (height < max_strip_height): keep as whole TABLE block,
  let VLM produce Markdown table directly — preserves full row/column structure.
- Large tables: split into horizontal strips of ~N rows each, each strip is still
  a TABLE block (not individual cells), so VLM can see column alignment.
- Grid line positions are detected and stored in metadata for cross-page merging.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .models import Block, BlockType, BBox


def resolve_table_split_policy(profile: str | None = None) -> str:
    raw = os.environ.get("OCR_TABLE_SPLIT_POLICY", "").strip().lower()
    aliases = {
        "off": "whole_table",
        "none": "whole_table",
        "whole": "whole_table",
        "whole_table": "whole_table",
        "legacy": "legacy_strip",
        "legacy_strip": "legacy_strip",
        "strip": "legacy_strip",
        "adaptive": "adaptive",
    }
    if raw:
        return aliases.get(raw, raw)
    resolved_profile = (profile or os.environ.get("OCR_VLM_PROFILE") or "").strip().lower()
    if resolved_profile in {"paddle", "paddleocr", "paddleocr_vl"}:
        return "adaptive"
    return "legacy_strip"


def analyze_table(
    table_block: Block,
    blocks_dir: Path,
    max_strip_height: int = 800,
    min_rows_per_strip: int = 3,
    profile: str | None = None,
) -> list[Block]:
    """Analyze table structure. Keep whole or split into row strips.

    Args:
        table_block: A Block of type TABLE with image_path set.
        blocks_dir: Directory to save cropped strip images.
        max_strip_height: If table height exceeds this, split into strips.
        min_rows_per_strip: Minimum rows per strip when splitting.

    Returns:
        List of TABLE blocks (1 if kept whole, multiple if split into strips).
    """
    if table_block.image_path is None:
        return [table_block]

    policy = resolve_table_split_policy(profile=profile)
    table_block.metadata["split_policy"] = policy
    if policy in {"whole_table", "adaptive"}:
        table_block.metadata["split_decision"] = "whole_table"
        return [table_block]

    return split_table_into_row_strips(
        table_block,
        blocks_dir,
        max_strip_height=max_strip_height,
        min_rows_per_strip=min_rows_per_strip,
        split_policy="legacy_strip",
    )


def split_table_into_row_strips(
    table_block: Block,
    blocks_dir: Path,
    max_strip_height: int = 800,
    min_rows_per_strip: int = 3,
    *,
    split_policy: str = "legacy_strip",
    filename_prefix: str = "table_strip",
) -> list[Block]:
    """Split a table image into horizontal row groups using the legacy grid path."""
    if table_block.image_path is None:
        return [table_block]

    img = cv2.imread(str(table_block.image_path))
    if img is None:
        return [table_block]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Detect grid lines for structure metadata
    grid_info = _detect_grid(gray, w, h)
    table_block.metadata["grid"] = grid_info
    table_block.metadata["split_policy"] = split_policy

    # Small table — keep whole
    if h <= max_strip_height:
        table_block.metadata["split_decision"] = "whole_table_small"
        return [table_block]

    # Large table — split into row strips
    h_positions = grid_info.get("h_lines", [])

    if len(h_positions) < 2:
        # No grid lines detected, can't split meaningfully
        table_block.metadata["split_decision"] = "whole_table_no_grid"
        return [table_block]

    # Ensure top and bottom boundaries
    if h_positions[0] > 10:
        h_positions = [0] + h_positions
    if h_positions[-1] < h - 10:
        h_positions = h_positions + [h]

    # Group rows into strips
    strips = _group_into_strips(h_positions, max_strip_height, min_rows_per_strip)

    if len(strips) <= 1:
        table_block.metadata["split_decision"] = "whole_table_single_strip"
        return [table_block]

    blocks_dir.mkdir(parents=True, exist_ok=True)
    pil_img = Image.open(table_block.image_path)
    ox, oy = table_block.bbox.x1, table_block.bbox.y1

    result: list[Block] = []
    for si, (sy1, sy2) in enumerate(strips):
        cropped = pil_img.crop((0, sy1, w, sy2))
        strip_path = blocks_dir / f"{filename_prefix}_{si:02d}.png"
        cropped.save(str(strip_path))

        result.append(Block(
            index=0,
            block_type=BlockType.TABLE,
            bbox=BBox(x1=ox, y1=oy + sy1, x2=ox + w, y2=oy + sy2),
            confidence=table_block.confidence,
            image_path=strip_path,
            metadata={
                "strip_index": si,
                "total_strips": len(strips),
                "grid": grid_info,
                "split_policy": split_policy,
                "split_decision": "row_group",
                "source_table_block": table_block.index,
            },
        ))

    pil_img.close()
    table_block.metadata["split_decision"] = "row_group"
    table_block.metadata["row_strip_count"] = len(result)
    return result


def _detect_grid(gray: np.ndarray, w: int, h: int) -> dict:
    """Detect horizontal and vertical grid line positions."""
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 15, 5,
    )

    # Horizontal lines
    h_kernel_len = max(w // 15, 30)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_kernel_len, 1))
    h_lines_img = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel, iterations=2)
    h_proj = np.sum(h_lines_img, axis=1)
    h_threshold = w * 0.15 * 255
    h_positions = _find_line_positions(h_proj, h_threshold)

    # Vertical lines
    v_kernel_len = max(h // 15, 30)
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_kernel_len))
    v_lines_img = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel, iterations=2)
    v_proj = np.sum(v_lines_img, axis=0)
    v_threshold = h * 0.10 * 255
    v_positions = _find_line_positions(v_proj, v_threshold)

    return {
        "h_lines": h_positions,
        "v_lines": v_positions,
        "n_rows": max(0, len(h_positions) - 1),
        "n_cols": max(0, len(v_positions) - 1),
    }


def _find_line_positions(
    projection: np.ndarray,
    threshold: float,
    merge_gap: int = 8,
) -> list[int]:
    """Find line positions from a projection profile."""
    above = np.where(projection > threshold)[0]
    if len(above) == 0:
        return []

    groups: list[list[int]] = []
    current_group = [above[0]]
    for i in range(1, len(above)):
        if above[i] - above[i - 1] <= merge_gap:
            current_group.append(above[i])
        else:
            groups.append(current_group)
            current_group = [above[i]]
    groups.append(current_group)

    return [int(np.median(g)) for g in groups]


def _group_into_strips(
    h_positions: list[int],
    max_height: int,
    min_rows: int,
) -> list[tuple[int, int]]:
    """Group row boundaries into strips that fit within max_height."""
    strips: list[tuple[int, int]] = []
    start_idx = 0

    while start_idx < len(h_positions) - 1:
        end_idx = start_idx + 1

        # Extend strip as far as possible within max_height
        while end_idx < len(h_positions) - 1:
            strip_h = h_positions[end_idx + 1] - h_positions[start_idx]
            if strip_h > max_height and (end_idx - start_idx) >= min_rows:
                break
            end_idx += 1

        strips.append((h_positions[start_idx], h_positions[end_idx]))
        start_idx = end_idx

    return strips
