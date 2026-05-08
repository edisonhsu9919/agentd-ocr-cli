"""Sidecar JSON output for OCR block provenance and statistics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import Document


def build_blocks_sidecar(doc: Document, *, mode: str) -> dict[str, Any]:
    pages: list[dict[str, Any]] = []
    stats = {
        "pdf_text_blocks": 0,
        "vlm_blocks": 0,
        "suppressed_blocks": 0,
        "fallback_pages": 0,
        "total_blocks": doc.total_blocks,
    }
    for page in doc.pages:
        page_blocks: list[dict[str, Any]] = []
        if not page.metadata.get("text_layer_available"):
            stats["fallback_pages"] += 1
        for block in page.blocks:
            source = block.metadata.get("content_source", "")
            if source == "pdf_text":
                stats["pdf_text_blocks"] += 1
            if str(source).startswith("vlm"):
                stats["vlm_blocks"] += 1
            if block.metadata.get("suppressed") or block.metadata.get("is_duplicate"):
                stats["suppressed_blocks"] += 1
            page_blocks.append({
                "index": block.index,
                "type": block.block_type.value,
                "bbox": block.bbox.to_dict(),
                "content_source": source,
                "text_coverage": block.metadata.get("text_coverage"),
                "text_span_count": block.metadata.get("text_span_count"),
                "vlm_profile": block.metadata.get("vlm_profile"),
                "prompt_kind": block.metadata.get("prompt_kind"),
                "finish_reason": block.metadata.get("finish_reason"),
                "prompt_tokens": block.metadata.get("prompt_tokens"),
                "completion_tokens": block.metadata.get("completion_tokens"),
                "max_tokens": block.metadata.get("max_tokens"),
                "truncated": bool(block.metadata.get("truncated")),
                "quality_warning": block.metadata.get("quality_warning") or [],
                "quality_failed": bool(block.metadata.get("quality_failed")),
                "whole_table_quality_warning": block.metadata.get("whole_table_quality_warning") or [],
                "whole_table_quality_failed": block.metadata.get("whole_table_quality_failed"),
                "whole_table_truncated": block.metadata.get("whole_table_truncated"),
                "table_postprocess": block.metadata.get("table_postprocess"),
                "table_parse_failed": bool(block.metadata.get("table_parse_failed")),
                "split_policy": block.metadata.get("split_policy"),
                "split_decision": block.metadata.get("split_decision"),
                "continuation_of": block.metadata.get("continuation_of"),
                "continues_to": block.metadata.get("continues_to"),
                "continuation_confirmed": block.metadata.get("continuation_confirmed"),
                "header_source": block.metadata.get("header_source"),
                "merged_pages": block.metadata.get("merged_pages"),
                "adaptive_fallback_attempted": bool(block.metadata.get("adaptive_fallback_attempted")),
                "adaptive_fallback_succeeded": block.metadata.get("adaptive_fallback_succeeded"),
                "adaptive_fallback_reason": block.metadata.get("adaptive_fallback_reason"),
                "adaptive_fallback_blocks": block.metadata.get("adaptive_fallback_blocks"),
                "adaptive_fallback_error": block.metadata.get("adaptive_fallback_error"),
                "adaptive_fallback_results": block.metadata.get("adaptive_fallback_results"),
                "raw_content": block.metadata.get("raw_content"),
                "raw_content_preview": block.metadata.get("raw_content_preview"),
                "suppressed": bool(block.metadata.get("suppressed") or block.metadata.get("is_duplicate")),
                "suppress_reason": block.metadata.get("suppress_reason"),
                "table_group_id": block.metadata.get("table_group_id"),
                "table_part_index": block.metadata.get("table_part_index"),
            })
        pages.append({
            "page": page.page_num,
            "text_layer_available": bool(page.metadata.get("text_layer_available")),
            "blocks": page_blocks,
        })
    return {
        "source": str(doc.source),
        "mode": mode,
        "pages": pages,
        "stats": stats,
    }


def save_blocks_sidecar(doc: Document, *, mode: str, path: Path | None = None) -> Path:
    if path is None:
        if doc.output_dir is None:
            raise ValueError("doc.output_dir is required when sidecar path is not provided")
        path = doc.output_dir / "result.blocks.json"
    payload = build_blocks_sidecar(doc, mode=mode)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    doc.metadata["blocks_sidecar"] = str(path)
    return path
