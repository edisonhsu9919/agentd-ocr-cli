"""Assemble recognized blocks into Markdown output."""

from __future__ import annotations

from pathlib import Path
import re

from .models import Block, BlockType, Document, Page


def assemble_page(page: Page) -> str:
    """Assemble a single page's blocks into Markdown."""
    parts: list[str] = []

    for block in page.blocks:
        # Skip duplicates (repeated headers/footers)
        if block.metadata.get("is_duplicate") or block.metadata.get("suppressed"):
            continue

        content = block.content.strip()
        if not content:
            continue

        if block.block_type == BlockType.TITLE:
            parts.append(f"## {content}")

        elif block.block_type == BlockType.TABLE:
            parts.append(ensure_markdown_table_header(content))

        elif block.block_type == BlockType.TABLE_CELL:
            parts.append(content)

        elif block.block_type == BlockType.IMAGE:
            parts.append(f"![图片]({block.image_path})")
            parts.append(f"*{content}*")

        elif block.block_type == BlockType.FORMULA:
            parts.append(content)

        elif block.block_type == BlockType.CAPTION:
            parts.append(f"*{content}*")

        elif block.block_type == BlockType.QRCODE:
            parts.append(f"[QR Code] `{content}`")

        else:
            # TEXT, HEADER, FOOTER, UNCOVERED, UNKNOWN, REFERENCE
            parts.append(content)

    return "\n\n".join(parts)


def _strip_table_header(md_table: str) -> str:
    """Remove the header row + separator from a Markdown table (for continuation).

    A Markdown table looks like:
        | H1 | H2 |
        |---|---|
        | D1 | D2 |

    For continuation tables, the header is a duplicate — strip it.
    """
    lines = md_table.strip().split("\n")
    if len(lines) <= 2:
        return md_table

    # Check if line 2 is a separator (|---|---|)
    if lines[1].replace(" ", "").replace("|", "").replace("-", "").replace(":", "") == "":
        return "\n".join(lines[2:])

    return md_table


def ensure_markdown_table_header(
    md_table: str,
    *,
    previous_header: list[str] | None = None,
    block: Block | None = None,
) -> str:
    lines = [line.strip() for line in md_table.strip().splitlines() if line.strip()]
    if not _is_pipe_row_run(lines):
        return md_table
    if len(lines) >= 2 and _is_separator_line(lines[1]):
        if block is not None:
            block.metadata.setdefault("header_source", "parsed")
        return "\n".join(lines)

    width = max(_pipe_cell_count(line) for line in lines)
    if previous_header and len(previous_header) == width:
        header = previous_header
        source = "previous_table"
    else:
        header = [f"Column {idx + 1}" for idx in range(width)]
        source = "generic"
    if block is not None:
        block.metadata["header_source"] = source
    normalized_rows = [_normalize_pipe_row(line, width) for line in lines]
    return "\n".join([
        _render_pipe_row(header),
        _render_separator(width),
        *normalized_rows,
    ])


def _table_body_rows(md_table: str) -> list[str]:
    lines = [line.strip() for line in md_table.strip().splitlines() if line.strip()]
    if len(lines) >= 2 and _is_separator_line(lines[1]):
        return lines[2:]
    return lines


def _extract_table_header(md_table: str) -> list[str] | None:
    lines = [line.strip() for line in md_table.strip().splitlines() if line.strip()]
    if len(lines) >= 2 and _is_separator_line(lines[1]):
        return _split_pipe_row(lines[0])
    return None


def _is_pipe_row_run(lines: list[str]) -> bool:
    pipe_rows = [line for line in lines if _is_pipe_row(line)]
    return len(pipe_rows) >= 1 and len(pipe_rows) == len(lines)


def _is_pipe_row(line: str) -> bool:
    return line.count("|") >= 2 and line.strip().startswith("|")


def _is_separator_line(line: str) -> bool:
    compact = line.replace(" ", "")
    return bool(re.fullmatch(r"\|?[:\-|]+", compact)) and "-" in compact


def _pipe_cell_count(line: str) -> int:
    return len(_split_pipe_row(line))


def _split_pipe_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _normalize_pipe_row(line: str, width: int) -> str:
    cells = _split_pipe_row(line)
    cells = cells + [""] * max(0, width - len(cells))
    return _render_pipe_row(cells[:width])


def _render_pipe_row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _render_separator(width: int) -> str:
    return "| " + " | ".join("---" for _ in range(width)) + " |"


def normalize_markdown_pipe_runs(markdown: str) -> str:
    lines = markdown.splitlines()
    result: list[str] = []
    index = 0
    while index < len(lines):
        if _is_pipe_row(lines[index]):
            end = index
            while end < len(lines) and _is_pipe_row(lines[end]):
                end += 1
            run = lines[index:end]
            if len(run) >= 2 and not any(_is_separator_line(line) for line in run):
                width = max(_pipe_cell_count(line) for line in run)
                result.append(_normalize_pipe_row(run[0], width))
                result.append(_render_separator(width))
                result.extend(_normalize_pipe_row(line, width) for line in run[1:])
            else:
                result.extend(run)
            index = end
        else:
            result.append(lines[index])
            index += 1
    return "\n".join(result)


def assemble_markdown(doc: Document) -> str:
    """Assemble a full document into Markdown.

    Handles:
    - Cross-page table merging (continuation tables appended without header)
    - Duplicate header/footer removal
    - Page separators for multi-page documents

    Also writes the Markdown to output_dir/result.md.

    Args:
        doc: Document with recognized blocks.

    Returns:
        The assembled Markdown string.
    """
    sections: list[str] = []
    previous_table_header: list[str] | None = None
    active_table_group_id: str | None = None

    for page in doc.pages:
        page_heading_added = False

        def add_page_heading() -> None:
            nonlocal page_heading_added
            if len(doc.pages) > 1 and not page_heading_added:
                sections.append(f"---\n### Page {page.page_num}\n")
                page_heading_added = True

        for block in page.blocks:
            if block.metadata.get("is_duplicate") or block.metadata.get("suppressed"):
                continue
            content = block.content.strip()
            if not content:
                continue

            if block.block_type == BlockType.TABLE:
                normalized = ensure_markdown_table_header(content, previous_header=previous_table_header, block=block)
                header = _extract_table_header(normalized) or previous_table_header
                is_continuation = bool(block.metadata.get("continuation_of")) and bool(sections)
                if is_continuation:
                    if active_table_group_id is None:
                        active_table_group_id = f"table_group_page_{block.metadata['continuation_of']}"
                    block.metadata["table_group_id"] = active_table_group_id
                    block.metadata.setdefault("merged_pages", [block.metadata.get("continuation_of"), page.page_num])
                    sections[-1] = sections[-1].rstrip() + "\n" + "\n".join(_table_body_rows(normalized))
                else:
                    add_page_heading()
                    active_table_group_id = f"table_group_page_{page.page_num}_{block.index}"
                    block.metadata["table_group_id"] = active_table_group_id
                    sections.append(normalized)
                previous_table_header = header
                continue

            active_table_group_id = None
            add_page_heading()
            if block.block_type == BlockType.TITLE:
                sections.append(f"## {content}")
            elif block.block_type == BlockType.TABLE_CELL:
                sections.append(content)
            elif block.block_type == BlockType.IMAGE:
                sections.append(f"![图片]({block.image_path})\n\n*{content}*")
            elif block.block_type == BlockType.FORMULA:
                sections.append(content)
            elif block.block_type == BlockType.CAPTION:
                sections.append(f"*{content}*")
            elif block.block_type == BlockType.QRCODE:
                sections.append(f"[QR Code] `{content}`")
            else:
                sections.append(content)

    markdown = normalize_markdown_pipe_runs("\n\n".join(sections))

    # Write to file
    if doc.output_dir:
        md_path = doc.output_dir / "result.md"
        md_path.write_text(markdown, encoding="utf-8")

    return markdown
