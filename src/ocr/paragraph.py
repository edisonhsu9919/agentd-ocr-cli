"""Paragraph recovery for PDF text-layer lines."""

from __future__ import annotations

import re

from .pdf_text import PdfTextSpan


_BULLET_RE = re.compile(r"^\s*(?:[-*•●]|[0-9]+[.)、]|[一二三四五六七八九十]+[、.])\s+")


def recover_paragraphs(lines: list[list[PdfTextSpan]]) -> list[str]:
    """Recover natural paragraphs from geometrically ordered PDF text lines."""
    if not lines:
        return []

    ordered = sorted(lines, key=lambda line: (_line_y(line), _line_x(line)))
    heights = [max(span.bbox_px.height for span in line) for line in ordered if line]
    median_height = sorted(heights)[len(heights) // 2] if heights else 12
    paragraphs: list[str] = []
    current = _line_text(ordered[0])
    previous = ordered[0]

    for line in ordered[1:]:
        text = _line_text(line)
        if not text:
            continue
        if _should_break(previous, line, text, median_height):
            if current.strip():
                paragraphs.append(current.strip())
            current = text
        else:
            current = _join_line(current, text)
        previous = line

    if current.strip():
        paragraphs.append(current.strip())
    return paragraphs


def _line_text(line: list[PdfTextSpan]) -> str:
    spans = sorted(line, key=lambda span: span.bbox_px.x1)
    if not spans:
        return ""
    char_widths = [
        span.bbox_px.width / max(len(span.text.strip()), 1)
        for span in spans
        if span.text.strip() and span.bbox_px.width > 0
    ]
    median_char_width = sorted(char_widths)[len(char_widths) // 2] if char_widths else 4
    gap_threshold = max(2.0, min(8.0, median_char_width * 0.55))

    parts: list[str] = []
    previous: PdfTextSpan | None = None
    for span in spans:
        text = span.text.strip()
        if not text:
            continue
        if previous is not None and parts:
            gap = span.bbox_px.x1 - previous.bbox_px.x2
            if gap > gap_threshold and _should_insert_span_space(parts[-1], text):
                parts.append(" ")
        parts.append(text)
        previous = span
    return "".join(parts).strip()


def _line_x(line: list[PdfTextSpan]) -> float:
    return min((span.bbox_px.x1 for span in line), default=0)


def _line_y(line: list[PdfTextSpan]) -> float:
    return min((span.bbox_px.y1 for span in line), default=0)


def _line_bottom(line: list[PdfTextSpan]) -> float:
    return max((span.bbox_px.y2 for span in line), default=0)


def _should_break(previous: list[PdfTextSpan], current: list[PdfTextSpan], text: str, line_height: float) -> bool:
    vertical_gap = _line_y(current) - _line_bottom(previous)
    indent_delta = _line_x(current) - _line_x(previous)
    if vertical_gap > max(8, line_height * 0.9):
        return True
    if _BULLET_RE.match(text):
        return True
    if indent_delta > max(18, line_height * 1.5):
        return True
    return False


def _join_line(previous_text: str, next_text: str) -> str:
    if not previous_text:
        return next_text
    if previous_text.endswith("-") and next_text[:1].islower():
        return previous_text[:-1] + next_text
    if _ends_with_ascii_word(previous_text) and _starts_with_ascii_word(next_text):
        return previous_text + " " + next_text
    return previous_text + next_text


def _ends_with_ascii_word(text: str) -> bool:
    return bool(text and re.search(r"[A-Za-z0-9]$", text))


def _starts_with_ascii_word(text: str) -> bool:
    return bool(text and re.match(r"^[A-Za-z0-9]", text))


def _should_insert_span_space(left_text: str, right_text: str) -> bool:
    left = left_text[-1:] if left_text else ""
    right = right_text[:1] if right_text else ""
    if not left or not right:
        return False
    if _is_cjk(left) and _is_cjk(right):
        return False
    return bool(re.match(r"[A-Za-z0-9,.;:!?)]", left) or re.match(r"[A-Za-z0-9([]", right))


def _is_cjk(char: str) -> bool:
    return bool(re.match(r"[\u3400-\u9fff]", char or ""))
