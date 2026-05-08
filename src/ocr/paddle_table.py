"""PaddleOCR-VL table token post-processing and output quality gates."""

from __future__ import annotations

import re
from dataclasses import dataclass


_CELL_START_TOKENS = {"<fcel>", "<lcel>", "<ucel>", "<xcel>", "<cell>"}
_CELL_END_TOKENS = {"<ecel>", "</cell>"}
_ROW_END_TOKENS = {"<nl>", "<row>", "</row>"}
_STRUCTURAL_TOKEN_RE = re.compile(
    r"<(?:[a-z]+cel|nl|cell|/cell|row|/row)>|<\|LOC_[^>]*\|>"
)
_TOKEN_STREAM_RE = re.compile(
    r"<(?:[a-z]+cel|nl|cell|/cell|row|/row)>|<\|LOC_[^>]*\|>"
)
_PADDLE_TOKEN = re.compile(r"<(?:[a-z]+cel|nl|cell|/cell|row|/row)>")
_LOC_TOKEN = re.compile(r"<\|LOC_[^>]*\|>")
_GENERIC_CELL_TOKEN = re.compile(r"<[a-z]+cel>")


@dataclass(frozen=True)
class PaddleTableParseResult:
    ok: bool
    markdown: str = ""
    rows: list[list[str]] | None = None
    error: str = ""


def parse_paddle_table_tokens(raw: str) -> PaddleTableParseResult:
    """Parse PaddleOCR-VL table token streams into Markdown table rows."""
    if not contains_paddle_table_tokens(raw):
        return PaddleTableParseResult(ok=False, error="no_paddle_table_tokens")

    rows: list[list[str]] = []
    row: list[str] = []
    cell_parts: list[str] = []

    def flush_cell() -> None:
        nonlocal cell_parts, row
        text = _clean_cell("".join(cell_parts))
        if text:
            row.append(text)
        cell_parts = []

    def flush_row() -> None:
        nonlocal row, rows
        flush_cell()
        if any(cell.strip() for cell in row):
            rows.append(row)
        row = []

    stream: list[str] = []
    cursor = 0
    for match in _TOKEN_STREAM_RE.finditer(raw):
        if match.start() > cursor:
            stream.append(raw[cursor:match.start()])
        stream.append(match.group(0))
        cursor = match.end()
    if cursor < len(raw):
        stream.append(raw[cursor:])

    for token in stream:
        if token in _CELL_START_TOKENS:
            flush_cell()
        elif token in _CELL_END_TOKENS:
            flush_cell()
        elif _GENERIC_CELL_TOKEN.fullmatch(token):
            flush_cell()
        elif token in _ROW_END_TOKENS:
            flush_row()
        elif _LOC_TOKEN.fullmatch(token):
            continue
        else:
            cell_parts.append(token)

    flush_row()
    rows = [row for row in rows if any(cell.strip() for cell in row)]
    if not rows:
        return PaddleTableParseResult(ok=False, error="empty_rows")
    width = max(len(row) for row in rows)
    padded = [row + [""] * (width - len(row)) for row in rows]
    markdown = render_markdown_table(padded)
    if contains_structural_tokens(markdown):
        return PaddleTableParseResult(ok=False, rows=padded, error="structural_token_leak")
    return PaddleTableParseResult(ok=True, rows=padded, markdown=markdown)


def contains_paddle_table_tokens(raw: str) -> bool:
    return bool(_PADDLE_TOKEN.search(raw or ""))


def contains_structural_tokens(text: str) -> bool:
    return bool(_STRUCTURAL_TOKEN_RE.search(text or ""))


def render_markdown_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    header = rows[0]
    body = rows[1:] or [[""] * len(header)]
    lines = [
        "| " + " | ".join(_escape_md_cell(cell) for cell in header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    lines.extend("| " + " | ".join(_escape_md_cell(cell) for cell in row) + " |" for row in body)
    return "\n".join(lines)


def assess_ocr_output_quality(
    raw: str,
    *,
    completion_tokens: int = 0,
    max_tokens: int = 0,
    finish_reason: str | None = None,
    is_table: bool = False,
    table_parse_ok: bool | None = None,
    block_type: str | None = None,
    prompt_kind: str | None = None,
) -> list[str]:
    warnings: list[str] = []
    if _LOC_TOKEN.search(raw or ""):
        warnings.append("loc_token_leak")
    if finish_reason == "length" or (max_tokens and completion_tokens >= max_tokens):
        warnings.append("likely_truncated")
    if _has_repetition(raw):
        warnings.append("repetition")
    if is_table and contains_paddle_table_tokens(raw) and table_parse_ok is False:
        warnings.append("table_token_parse_failed")
    if _language_noise(raw):
        if _is_formula_context(block_type=block_type, prompt_kind=prompt_kind):
            pass
        elif _looks_formula_like(raw):
            warnings.append("formula_like_language_noise")
        else:
            warnings.append("language_noise")
    return warnings


def placeholder_for_block(block_id: str | int, *, reason: str) -> str:
    return f"[识别结果已拦截：{reason}，见 result.blocks.json 中 block_id={block_id}]"


def _clean_cell(value: str) -> str:
    value = _STRUCTURAL_TOKEN_RE.sub("", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def _escape_md_cell(value: str) -> str:
    cleaned = _STRUCTURAL_TOKEN_RE.sub("", str(value))
    cleaned = cleaned.replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>")
    cleaned = re.sub(r"[ \t\r\f\v]+", " ", cleaned)
    return cleaned.strip()


def _has_repetition(raw: str) -> bool:
    tokens = re.findall(r"<[^>]+>|[\w\u4e00-\u9fff]+", raw or "")
    if len(tokens) < 12:
        return False
    for index in range(0, len(tokens) - 5):
        window = tokens[index:index + 3]
        if window and tokens[index + 3:index + 6] == window and tokens[index + 6:index + 9] == window:
            return True
    return False


def _language_noise(raw: str) -> bool:
    if not raw or len(raw) < 200:
        return False
    noisy = len(re.findall(r"[^\u4e00-\u9fffA-Za-z0-9\s，。；：、,.|()（）【】\[\]<>/_-]", raw))
    return noisy / max(len(raw), 1) > 0.12


def _is_formula_context(*, block_type: str | None, prompt_kind: str | None) -> bool:
    return (block_type or "").lower() == "formula" or (prompt_kind or "").lower() == "formula_recognition"


def _looks_formula_like(raw: str) -> bool:
    text = raw or ""
    if not text:
        return False
    latex_hits = len(re.findall(r"\\(?:alpha|beta|gamma|delta|theta|lambda|ln|log|sum|frac|text|hat|bar|sigma|epsilon)\b", text))
    math_marks = len(re.findall(r"(?:[_^]\{?[\w]+\}?|[=+\-*/≤≥≈∑√])", text))
    return latex_hits >= 1 or math_marks >= 6
