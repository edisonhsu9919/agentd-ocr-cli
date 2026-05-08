"""VLM client for block content recognition via OpenAI-compatible API."""

from __future__ import annotations

import asyncio
import base64
import os
import time
from pathlib import Path

from openai import AsyncOpenAI
from rich.console import Console

from .models import Block, BlockType, Document
from .paddle_table import (
    assess_ocr_output_quality,
    contains_paddle_table_tokens,
    contains_structural_tokens,
    parse_paddle_table_tokens,
    placeholder_for_block,
)
from .table_split import split_table_into_row_strips

console = Console()

# Default system prompt (can be overridden for thinking models)
SYSTEM_PROMPT = "You are a precise OCR assistant. Output recognized text only, no explanations."

# Prompt templates per block type
PROMPTS: dict[BlockType, str] = {
    BlockType.TEXT: (
        "请精确识别这张图片中的所有文字内容，保持原始排版格式。"
        "只输出识别到的文字，不要添加任何解释。"
    ),
    BlockType.TITLE: (
        "请精确识别这张图片中的标题文字。只输出文字内容。"
    ),
    BlockType.TABLE: (
        "请将这张表格图片转换为 Markdown 表格格式。"
        "保持行列结构准确，只输出 Markdown 表格。"
    ),
    BlockType.TABLE_CELL: (
        "请精确识别这个表格单元格中的所有文字内容。"
        "保持原始排版，只输出识别到的文字，不要解释。"
    ),
    BlockType.IMAGE: (
        "请描述这张图片的内容，包括主要元素和含义。用中文简洁描述。"
    ),
    BlockType.FORMULA: (
        "请将这个数学公式转换为 LaTeX 格式。只输出 LaTeX 代码，用 $ 包裹。"
    ),
    BlockType.CAPTION: (
        "请精确识别这段说明文字。只输出文字内容。"
    ),
    BlockType.HEADER: (
        "请精确识别这段页眉文字。只输出文字内容。"
    ),
    BlockType.FOOTER: (
        "请精确识别这段页脚文字。只输出文字内容。"
    ),
    BlockType.UNCOVERED: (
        "请精确识别这张图片中的所有文字内容，保持原始排版格式。"
        "如果包含印章、logo等非文字元素，请简要标注。只输出识别结果。"
    ),
    BlockType.QRCODE: (
        "这是一个二维码图片。请简要描述。"
    ),
}

DEFAULT_PROMPT = "请精确识别这张图片中的所有内容，只输出识别结果。"
PADDLE_PROMPTS: dict[BlockType, str] = {
    BlockType.TABLE: "Table Recognition:",
    BlockType.TABLE_CELL: "Table Recognition:",
    BlockType.FORMULA: "Formula Recognition:",
    BlockType.IMAGE: "Chart Recognition:",
    BlockType.TEXT: "OCR:",
    BlockType.TITLE: "OCR:",
    BlockType.CAPTION: "OCR:",
    BlockType.HEADER: "OCR:",
    BlockType.FOOTER: "OCR:",
    BlockType.UNCOVERED: "OCR:",
}

# Base max_tokens per block type (before area scaling)
_BASE_MAX_TOKENS: dict[BlockType, int] = {
    BlockType.TABLE_CELL: 512,
    BlockType.FOOTER: 256,
    BlockType.HEADER: 256,
    BlockType.CAPTION: 256,
    BlockType.QRCODE: 64,
    BlockType.FORMULA: 512,
}
_DEFAULT_BASE_TOKENS = 4096
_MIN_TOKENS = 256


def _estimate_max_tokens(block: Block) -> int:
    """Estimate max_tokens based on block type and pixel area.

    Small blocks get fewer tokens to prevent runaway generation.
    Large text/uncovered blocks get up to 4096.
    """
    base = _BASE_MAX_TOKENS.get(block.block_type, _DEFAULT_BASE_TOKENS)

    # Scale by area: 200k px² gets full base tokens
    area = block.bbox.area
    scale = min(1.0, area / 200_000)
    tokens = max(_MIN_TOKENS, int(base * max(scale, 0.4)))

    return tokens


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def resolve_vlm_profile(profile: str | None = None) -> str:
    value = (profile or os.environ.get("OCR_VLM_PROFILE") or "generic_vlm").strip().lower()
    return "paddleocr_vl" if value in {"paddle", "paddleocr", "paddleocr_vl"} else "generic_vlm"


def _prompt_for_block(block: Block, *, profile: str) -> tuple[str, str]:
    if profile == "paddleocr_vl":
        prompt = PADDLE_PROMPTS.get(block.block_type, "OCR:")
        return prompt, prompt.rstrip(":").lower().replace(" ", "_")
    return PROMPTS.get(block.block_type, DEFAULT_PROMPT), block.block_type.value


def _max_tokens_for_block(block: Block, *, max_tokens_table: int | None = None) -> int:
    if block.block_type in {BlockType.TABLE, BlockType.TABLE_CELL} and max_tokens_table:
        return int(max_tokens_table)
    return _estimate_max_tokens(block)


def _image_to_data_url(image_path: Path) -> str:
    """Convert an image file to a base64 data URL."""
    data = image_path.read_bytes()
    b64 = base64.b64encode(data).decode("utf-8")
    suffix = image_path.suffix.lower()
    mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}.get(suffix, "image/png")
    return f"data:{mime};base64,{b64}"


async def _recognize_block(
    client: AsyncOpenAI,
    model: str,
    block: Block,
    *,
    profile: str = "generic_vlm",
    temperature: float = 0.0,
    max_tokens_table: int | None = None,
) -> str:
    """Send a single block image to VLM for recognition."""
    if block.image_path is None or not block.image_path.exists():
        return ""

    prompt, prompt_kind = _prompt_for_block(block, profile=profile)
    data_url = _image_to_data_url(block.image_path)
    max_tokens = _max_tokens_for_block(block, max_tokens_table=max_tokens_table)
    messages = []
    if profile != "paddleocr_vl":
        messages.append({"role": "system", "content": SYSTEM_PROMPT})
    messages.append({
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": data_url}},
        ],
    })
    extra_body = {"chat_template_kwargs": {"enable_thinking": False}} if profile == "paddleocr_vl" else None

    t0 = time.time()
    kwargs = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if extra_body:
        kwargs["extra_body"] = extra_body
    response = await client.chat.completions.create(**kwargs)
    elapsed = time.time() - t0

    choice = response.choices[0] if response.choices else None
    raw_content = choice.message.content.strip() if choice and choice.message.content else ""
    finish_reason = getattr(choice, "finish_reason", None) if choice else None
    usage = response.usage
    completion_tokens = usage.completion_tokens if usage else 0
    prompt_tokens = usage.prompt_tokens if usage else 0

    content = _postprocess_block_content(
        block,
        raw_content,
        profile=profile,
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        max_tokens=max_tokens,
        elapsed=elapsed,
        prompt_kind=prompt_kind,
        temperature=temperature,
    )
    status = " TRUNCATED" if block.metadata.get("truncated") else ""

    console.print(
        f"    [dim]block {block.index:2d} ({block.block_type.value:12s}) "
        f"{elapsed:5.1f}s  {completion_tokens:3d}/{max_tokens} tokens "
        f"finish={finish_reason or ''} profile={profile} prompt={prompt_kind}{status}[/dim]"
    )

    return content


def _adaptive_fallback_reasons(block: Block) -> list[str]:
    if block.block_type not in {BlockType.TABLE, BlockType.TABLE_CELL}:
        return []
    if block.metadata.get("split_policy") != "adaptive":
        return []

    reasons: list[str] = []
    if block.metadata.get("truncated"):
        reasons.append("truncated")
    warnings = block.metadata.get("quality_warning")
    if isinstance(warnings, list):
        for warning in warnings:
            if warning in {"loc_token_leak", "likely_truncated", "language_noise", "repetition", "table_token_parse_failed"}:
                reasons.append(str(warning))
    if block.metadata.get("table_parse_failed"):
        reasons.append("table_parse_failed")
    return sorted(set(reasons))


async def _recognize_adaptive_table_fallback(
    client: AsyncOpenAI,
    model: str,
    block: Block,
    *,
    profile: str,
    temperature: float,
    max_tokens_table: int | None,
) -> str | None:
    """Retry a failed adaptive whole-table recognition as row groups."""
    reasons = _adaptive_fallback_reasons(block)
    if not reasons or block.image_path is None:
        return None

    block.metadata["adaptive_fallback_attempted"] = True
    block.metadata["adaptive_fallback_reason"] = reasons
    blocks_dir = block.image_path.parent
    strips = split_table_into_row_strips(
        block,
        blocks_dir,
        split_policy="adaptive_fallback_row_group",
        filename_prefix=f"table_fallback_{block.index:02d}",
    )
    if len(strips) <= 1 and strips[0] is block:
        block.metadata["adaptive_fallback_succeeded"] = False
        block.metadata["adaptive_fallback_error"] = "row_group_split_unavailable"
        block.metadata["split_decision"] = "whole_table_fallback_unavailable"
        return None

    contents: list[str] = []
    strip_results: list[dict] = []
    for strip_index, strip in enumerate(strips):
        strip.index = block.index * 1000 + strip_index + 1
        strip_content = await _recognize_block(
            client,
            model,
            strip,
            profile=profile,
            temperature=temperature,
            max_tokens_table=max_tokens_table,
        )
        contents.append(strip_content)
        strip_results.append({
            "strip_index": strip_index,
            "block_id": strip.index,
            "finish_reason": strip.metadata.get("finish_reason"),
            "completion_tokens": strip.metadata.get("completion_tokens"),
            "max_tokens": strip.metadata.get("max_tokens"),
            "truncated": bool(strip.metadata.get("truncated")),
            "quality_warning": strip.metadata.get("quality_warning") or [],
            "quality_failed": bool(strip.metadata.get("quality_failed")),
            "table_postprocess": strip.metadata.get("table_postprocess"),
            "table_parse_failed": bool(strip.metadata.get("table_parse_failed")),
            "content_preview": strip_content[:500],
        })

    block.metadata["adaptive_fallback_results"] = strip_results
    block.metadata["adaptive_fallback_blocks"] = len(strips)
    block.metadata["split_decision"] = "row_group_fallback"

    usable = [content for content, strip in zip(contents, strips) if content.strip() and not strip.metadata.get("quality_failed")]
    if not usable:
        block.metadata["adaptive_fallback_succeeded"] = False
        block.metadata["adaptive_fallback_error"] = "all_row_groups_failed_quality_gate"
        return None

    block.metadata["adaptive_fallback_succeeded"] = True
    block.metadata["content_source"] = "vlm_table_adaptive_fallback"
    block.metadata["whole_table_quality_warning"] = block.metadata.get("quality_warning") or []
    block.metadata["whole_table_quality_failed"] = bool(block.metadata.get("quality_failed"))
    block.metadata["whole_table_truncated"] = bool(block.metadata.get("truncated"))
    fallback_warnings = sorted({
        str(warning)
        for result in strip_results
        for warning in (result.get("quality_warning") or [])
    })
    block.metadata["quality_warning"] = fallback_warnings
    block.metadata["quality_failed"] = any(bool(result.get("quality_failed")) for result in strip_results)
    block.metadata["truncated"] = any(bool(result.get("truncated")) for result in strip_results)
    return "\n\n".join(contents)


def _postprocess_block_content(
    block: Block,
    raw_content: str,
    *,
    profile: str,
    finish_reason: str | None,
    prompt_tokens: int,
    completion_tokens: int,
    max_tokens: int,
    elapsed: float,
    prompt_kind: str,
    temperature: float,
) -> str:
    block.metadata.update({
        "vlm_profile": profile,
        "prompt_kind": prompt_kind,
        "temperature": temperature,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "max_tokens": max_tokens,
        "vlm_elapsed": round(elapsed, 3),
        "image_width": round(block.bbox.width, 2),
        "image_height": round(block.bbox.height, 2),
    })
    if finish_reason == "length" or (max_tokens and completion_tokens >= max_tokens):
        block.metadata["truncated"] = True

    table_parse_ok: bool | None = None
    content = raw_content
    if block.block_type in {BlockType.TABLE, BlockType.TABLE_CELL} and profile == "paddleocr_vl":
        if contains_paddle_table_tokens(raw_content):
            parsed = parse_paddle_table_tokens(raw_content)
            table_parse_ok = parsed.ok
            if parsed.ok:
                content = parsed.markdown
                block.metadata["table_postprocess"] = "paddle_tokens_to_markdown"
            else:
                block.metadata["table_parse_failed"] = True
                block.metadata["table_parse_error"] = parsed.error

    warnings = assess_ocr_output_quality(
        raw_content,
        completion_tokens=completion_tokens,
        max_tokens=max_tokens,
        finish_reason=finish_reason,
        is_table=block.block_type in {BlockType.TABLE, BlockType.TABLE_CELL},
        table_parse_ok=table_parse_ok,
        block_type=block.block_type.value,
        prompt_kind=prompt_kind,
    )
    if warnings:
        block.metadata["quality_warning"] = warnings
    if len(raw_content) <= 4000:
        block.metadata["raw_content"] = raw_content
    else:
        block.metadata["raw_content_preview"] = raw_content[:4000]
        block.metadata["raw_content_truncated_for_sidecar"] = True

    if contains_structural_tokens(content):
        warnings = sorted(set(warnings + ["structural_token_leak"]))
        block.metadata["quality_warning"] = warnings
        block.metadata["quality_failed"] = True
        return placeholder_for_block(block.index, reason="structural_token_leak")

    severe = set(warnings) & {"loc_token_leak", "likely_truncated", "language_noise", "repetition", "table_token_parse_failed"}
    if table_parse_ok is True and not contains_structural_tokens(content):
        severe.discard("loc_token_leak")
    if severe:
        block.metadata["quality_failed"] = True
        reason = ",".join(sorted(severe))
        return placeholder_for_block(block.index, reason=reason)
    return content


async def _recognize_blocks_async(
    blocks: list[Block],
    api_base: str,
    model: str,
    api_key: str | None = None,
    max_concurrent: int = 4,
    profile: str = "generic_vlm",
    temperature: float = 0.0,
    timeout: float = 900,
    max_retries: int = 1,
    max_tokens_table: int | None = None,
) -> None:
    """Recognize all blocks concurrently with rate limiting."""
    resolved_api_key = (
        api_key
        or os.environ.get("OCR_VLM_API_KEY")
        or os.environ.get("VLM_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or "not-needed"
    )
    client = AsyncOpenAI(
        base_url=api_base,
        api_key=resolved_api_key,
        timeout=timeout,
        max_retries=max_retries,
    )
    semaphore = asyncio.Semaphore(max_concurrent)

    async def _task(block: Block) -> None:
        # Skip QR codes — already decoded
        if block.block_type == BlockType.QRCODE:
            block.content = block.metadata.get("decoded", "")
            return

        async with semaphore:
            block.content = await _recognize_block(
                client,
                model,
                block,
                profile=profile,
                temperature=temperature,
                max_tokens_table=max_tokens_table,
            )
            fallback_content = await _recognize_adaptive_table_fallback(
                client,
                model,
                block,
                profile=profile,
                temperature=temperature,
                max_tokens_table=max_tokens_table,
            )
            if fallback_content is not None:
                block.content = fallback_content
            block.metadata.setdefault("content_source", "vlm")

    await asyncio.gather(*[_task(b) for b in blocks])


def recognize_blocks(
    doc: Document,
    api_base: str = "http://127.0.0.1:8090/v1",
    model: str = "qwen-vl",
    api_key: str | None = None,
    max_concurrent: int = 4,
    blocks: list[Block] | None = None,
    profile: str | None = None,
    temperature: float | None = None,
    timeout: float | None = None,
    max_retries: int | None = None,
    max_tokens_table: int | None = None,
) -> None:
    """Run VLM recognition on all blocks of a document (in-place).

    Args:
        doc: Document with blocks populated.
        api_base: OpenAI-compatible API base URL.
        model: Model name on the server.
        max_concurrent: Max parallel requests.
    """
    all_blocks = blocks if blocks is not None else [b for page in doc.pages for b in page.blocks]
    if not all_blocks:
        return

    resolved_profile = resolve_vlm_profile(profile)
    resolved_temperature = _env_float("OCR_VLM_TEMPERATURE", 0.0) if temperature is None else float(temperature)
    resolved_timeout = _env_float("OCR_VLM_TIMEOUT", 900) if timeout is None else float(timeout)
    resolved_max_retries = _env_int("OCR_VLM_MAX_RETRIES", 1) if max_retries is None else int(max_retries)
    resolved_max_tokens_table = max_tokens_table or _env_int("OCR_VLM_MAX_TOKENS_TABLE", 4096)
    vlm_count = sum(1 for b in all_blocks if b.block_type != BlockType.QRCODE)
    console.print(
        f"  [cyan]VLM recognizing {vlm_count} blocks "
        f"(concurrent={max_concurrent}, profile={resolved_profile}, temperature={resolved_temperature})...[/cyan]"
    )
    t0 = time.time()

    asyncio.run(_recognize_blocks_async(
        all_blocks,
        api_base,
        model,
        api_key,
        max_concurrent,
        profile=resolved_profile,
        temperature=resolved_temperature,
        timeout=resolved_timeout,
        max_retries=resolved_max_retries,
        max_tokens_table=resolved_max_tokens_table,
    ))

    elapsed = time.time() - t0
    console.print(f"  [cyan]VLM done in {elapsed:.1f}s[/cyan]")
