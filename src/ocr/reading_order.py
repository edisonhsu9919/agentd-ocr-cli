"""Reading order detection: multi-column aware geometric sorting."""

from __future__ import annotations

from .models import Block


def sort_reading_order(blocks: list[Block], page_width: float) -> list[Block]:
    """Sort blocks in natural reading order with multi-column awareness.

    Algorithm:
    1. Detect column layout by analyzing block x-positions.
    2. Assign each block to a column.
    3. Sort: left column → right column, top → bottom within each column.

    Args:
        blocks: Unsorted list of blocks.
        page_width: Page width in pixels (used for column detection).

    Returns:
        New list of blocks sorted in reading order.
    """
    if len(blocks) <= 1:
        return list(blocks)

    columns = _detect_columns(blocks, page_width)

    # Sort columns left to right, blocks within each column top to bottom
    sorted_blocks: list[Block] = []
    for col_blocks in columns:
        col_blocks.sort(key=lambda b: b.bbox.y1)
        sorted_blocks.extend(col_blocks)

    return sorted_blocks


def _detect_columns(blocks: list[Block], page_width: float) -> list[list[Block]]:
    """Detect column structure and assign blocks to columns.

    Uses a simple heuristic:
    - If most blocks span > 60% of page width → single column
    - Otherwise, cluster blocks by x-center into columns

    Returns:
        List of column groups, sorted left to right.
    """
    # Check for full-width blocks (likely single column)
    wide_threshold = page_width * 0.6
    wide_count = sum(1 for b in blocks if b.bbox.width > wide_threshold)

    if wide_count > len(blocks) * 0.5:
        # Majority are wide → treat as single column, simple top-to-bottom
        return [list(blocks)]

    # Try to detect multi-column layout
    # Use x-center positions to cluster
    centers = [(b, b.bbox.center[0]) for b in blocks]

    # Simple 2-column detection: split at page midpoint
    mid_x = page_width / 2
    left_col: list[Block] = []
    right_col: list[Block] = []
    full_width: list[Block] = []

    for block, cx in centers:
        if block.bbox.width > wide_threshold:
            # Full-width block (e.g., title spanning columns)
            full_width.append(block)
        elif cx < mid_x:
            left_col.append(block)
        else:
            right_col.append(block)

    # If one side is nearly empty, it's probably single column
    if len(left_col) <= 1 or len(right_col) <= 1:
        return [list(blocks)]

    # Build column groups with full-width blocks inserted by y-position
    columns: list[list[Block]] = []
    if full_width:
        # Insert full-width blocks as separate "columns" at their y-position
        # This ensures headers/titles appear before column content
        full_width.sort(key=lambda b: b.bbox.y1)
        left_col.sort(key=lambda b: b.bbox.y1)
        right_col.sort(key=lambda b: b.bbox.y1)

        result = _interleave_fullwidth(full_width, left_col, right_col)
        return [[b] for group in result for b in group] if not result else result
    else:
        columns.append(left_col)
        columns.append(right_col)

    # Sort columns left to right by average x-center
    columns.sort(key=lambda col: sum(b.bbox.center[0] for b in col) / len(col))

    return columns


def _interleave_fullwidth(
    full_width: list[Block],
    left_col: list[Block],
    right_col: list[Block],
) -> list[list[Block]]:
    """Interleave full-width blocks with column content by y-position.

    Full-width blocks (e.g., titles) that appear above column content
    should come first. Column content between full-width blocks is
    read left → right.
    """
    # Merge everything with position markers
    events: list[tuple[float, str, Block]] = []
    for b in full_width:
        events.append((b.bbox.y1, "full", b))
    for b in left_col:
        events.append((b.bbox.y1, "left", b))
    for b in right_col:
        events.append((b.bbox.y1, "right", b))

    events.sort(key=lambda e: e[0])

    # Group into segments separated by full-width blocks
    result: list[list[Block]] = []
    current_left: list[Block] = []
    current_right: list[Block] = []

    for y, kind, block in events:
        if kind == "full":
            # Flush accumulated column blocks
            if current_left or current_right:
                if current_left:
                    current_left.sort(key=lambda b: b.bbox.y1)
                    result.append(current_left)
                if current_right:
                    current_right.sort(key=lambda b: b.bbox.y1)
                    result.append(current_right)
                current_left = []
                current_right = []
            result.append([block])
        elif kind == "left":
            current_left.append(block)
        else:
            current_right.append(block)

    # Flush remaining
    if current_left:
        current_left.sort(key=lambda b: b.bbox.y1)
        result.append(current_left)
    if current_right:
        current_right.sort(key=lambda b: b.bbox.y1)
        result.append(current_right)

    return result
