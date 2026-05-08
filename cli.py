#!/usr/bin/env python3
"""Managed OCR CLI for AgentD-oriented document tasks."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from rich.console import Console


def _stderr_console() -> Console:
    return Console(file=sys.stderr, force_terminal=False, color_system=None)


def _patch_module_consoles() -> None:
    """Force upstream rich output to stderr so stdout stays JSON-only."""
    stderr_console = _stderr_console()
    for module_name in ("ocr.pipeline", "ocr.vlm"):
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        if hasattr(module, "console"):
            module.console = stderr_console


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value is None or not str(value).strip():
        return default
    return str(value).strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _resolve_vlm(args: argparse.Namespace, required: bool) -> tuple[str | None, str, int]:
    api_base = args.vlm_api or _env("OCR_VLM_API_BASE")
    model = args.vlm_model or _env("OCR_VLM_MODEL", "qwen-vl") or "qwen-vl"
    concurrent = args.vlm_concurrent or _env_int("OCR_VLM_CONCURRENT", 1)
    if required and not api_base:
        raise ValueError(
            "VLM endpoint is required. Pass --vlm-api or set OCR_VLM_API_BASE in service .env."
        )
    return api_base, model, concurrent


def _resolve_runtime_defaults(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "dpi": args.dpi if args.dpi is not None else _env_int("OCR_DPI", 200),
        "conf": args.conf if args.conf is not None else _env_float("OCR_CONF", 0.25),
        "imgsz": args.imgsz if args.imgsz is not None else _env_int("OCR_IMGSZ", 1024),
        "device": args.device or _env("OCR_DEVICE", "cpu") or "cpu",
    }


def _ensure_input_file(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.exists() or not resolved.is_file():
        raise FileNotFoundError(f"Input file not found: {resolved}")
    return resolved


def _json_print(payload: dict[str, Any]) -> int:
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def _json_error(command: str, error: str, **extra: Any) -> int:
    payload: dict[str, Any] = {
        "success": False,
        "command": command,
        "error": error,
    }
    payload.update(extra)
    print(json.dumps(payload, ensure_ascii=False))
    return 1


def cmd_health(_: argparse.Namespace) -> int:
    payload = {
        "success": True,
        "command": "health",
        "service": "ocr-cli",
        "defaults": {
            "vlm_api_base": _env("OCR_VLM_API_BASE"),
            "vlm_model": _env("OCR_VLM_MODEL"),
            "vlm_concurrent": _env_int("OCR_VLM_CONCURRENT", 1),
            "dpi": _env_int("OCR_DPI", 200),
            "conf": _env_float("OCR_CONF", 0.25),
            "imgsz": _env_int("OCR_IMGSZ", 1024),
            "device": _env("OCR_DEVICE", "cpu"),
        },
    }
    return _json_print(payload)


def cmd_to_markdown(args: argparse.Namespace) -> int:
    from ocr.pipeline import run_pipeline
    from ocr.pdf_converter import is_pdf

    _patch_module_consoles()

    input_path = _ensure_input_file(Path(args.input))
    output_markdown = Path(args.output_markdown).resolve()
    output_markdown.parent.mkdir(parents=True, exist_ok=True)

    work_dir = (
        Path(args.work_dir).resolve()
        if args.work_dir
        else output_markdown.parent / f"{input_path.stem}_ocr"
    )
    work_dir.mkdir(parents=True, exist_ok=True)

    runtime = _resolve_runtime_defaults(args)
    mode = args.mode or "ocr-only"
    vlm_required = mode == "ocr-only" or not is_pdf(input_path)
    vlm_api, vlm_model, vlm_concurrent = _resolve_vlm(args, required=vlm_required)
    vlm_profile = args.vlm_profile or _env("OCR_VLM_PROFILE")
    vlm_temperature = (
        args.vlm_temperature
        if args.vlm_temperature is not None
        else _env_float("OCR_VLM_TEMPERATURE", 0.0)
    )
    vlm_timeout = (
        args.vlm_timeout
        if args.vlm_timeout is not None
        else _env_float("OCR_VLM_TIMEOUT", 900)
    )
    vlm_max_retries = (
        args.vlm_max_retries
        if args.vlm_max_retries is not None
        else _env_int("OCR_VLM_MAX_RETRIES", 1)
    )
    vlm_max_tokens_table = (
        args.vlm_max_tokens_table
        if args.vlm_max_tokens_table is not None
        else _env_int("OCR_VLM_MAX_TOKENS_TABLE", 4096)
    )
    vlm_api_key = (
        _env("OCR_VLM_API_KEY")
        or _env("VLM_API_KEY")
        or _env("OPENAI_API_KEY")
    )

    print(f"[ocr-cli] OCR start: {input_path.name}", file=sys.stderr, flush=True)
    print(f"[ocr-cli] artifacts root: {work_dir}", file=sys.stderr, flush=True)

    with contextlib.redirect_stdout(sys.stderr):
        docs = run_pipeline(
            input_path=input_path,
            output_dir=work_dir,
            dpi=runtime["dpi"],
            conf=runtime["conf"],
            imgsz=runtime["imgsz"],
            device=runtime["device"],
            visualize=args.visualize,
            vlm_api=vlm_api,
            vlm_model=vlm_model,
            vlm_api_key=vlm_api_key,
            vlm_concurrent=vlm_concurrent,
            mode=mode,
            emit_sidecar=bool(args.emit_sidecar),
            vlm_profile=vlm_profile,
            vlm_temperature=vlm_temperature,
            vlm_timeout=vlm_timeout,
            vlm_max_retries=vlm_max_retries,
            vlm_max_tokens_table=vlm_max_tokens_table,
            log_file=Path(args.log).resolve() if args.log else None,
        )

    if not docs:
        raise RuntimeError("OCR pipeline returned no document.")

    doc = docs[0]
    doc_dir = Path(doc.output_dir).resolve()
    markdown_path = doc_dir / "result.md"
    manifest_path = doc_dir / "manifest.json"
    sidecar_path = doc_dir / "result.blocks.json"
    if not markdown_path.exists():
        raise FileNotFoundError(f"Expected OCR markdown not found: {markdown_path}")

    shutil.copy2(markdown_path, output_markdown)
    print(f"[ocr-cli] final markdown saved: {output_markdown}", file=sys.stderr, flush=True)

    payload = {
        "success": True,
        "command": "to-markdown",
        "input": str(input_path),
        "output_markdown": str(output_markdown),
        "artifacts_root": str(work_dir),
        "document_dir": str(doc_dir),
        "manifest": str(manifest_path),
        "generated_markdown": str(markdown_path),
        "blocks_sidecar": str(sidecar_path) if sidecar_path.exists() else None,
        "mode": mode,
        "total_pages": len(doc.pages),
        "total_blocks": doc.total_blocks,
        "visualize": bool(args.visualize),
        "vlm_api": vlm_api,
        "vlm_model": vlm_model,
        "vlm_profile": vlm_profile,
        "vlm_temperature": vlm_temperature,
    }
    return _json_print(payload)


def cmd_layout(args: argparse.Namespace) -> int:
    from ocr.pipeline import process_file_layout

    _patch_module_consoles()

    input_path = _ensure_input_file(Path(args.input))
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    runtime = _resolve_runtime_defaults(args)

    print(f"[ocr-cli] layout start: {input_path.name}", file=sys.stderr, flush=True)
    with contextlib.redirect_stdout(sys.stderr):
        doc = process_file_layout(
            file_path=input_path,
            output_base=output_dir,
            dpi=runtime["dpi"],
            conf=runtime["conf"],
            imgsz=runtime["imgsz"],
            device=runtime["device"],
            visualize=args.visualize,
        )

    doc_dir = Path(doc.output_dir).resolve()
    payload = {
        "success": True,
        "command": "layout",
        "input": str(input_path),
        "output_dir": str(output_dir),
        "document_dir": str(doc_dir),
        "manifest": str(doc_dir / "manifest.json"),
        "total_pages": len(doc.pages),
        "total_blocks": doc.total_blocks,
        "visualize": bool(args.visualize),
    }
    return _json_print(payload)


def cmd_qr_detect(args: argparse.Namespace) -> int:
    from ocr.pdf_converter import image_to_page, is_pdf, pdf_to_pages
    from ocr.qr_detect import detect_qrcodes

    input_path = _ensure_input_file(Path(args.input))
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[ocr-cli] qr detect start: {input_path.name}", file=sys.stderr, flush=True)
    pages_dir = output_dir / "pages"
    pages = (
        pdf_to_pages(input_path, pages_dir, dpi=args.dpi)
        if is_pdf(input_path)
        else [image_to_page(input_path, pages_dir)]
    )

    results: list[dict[str, Any]] = []
    for page in pages:
        qr_dir = output_dir / "qr" / f"page_{page.page_num:04d}"
        qr_blocks = detect_qrcodes(page, qr_dir)
        for block in qr_blocks:
            results.append(
                {
                    "page": page.page_num,
                    "bbox": block.bbox.to_dict(),
                    "decoded": block.metadata.get("decoded", ""),
                    "image": str(block.image_path) if block.image_path else None,
                }
            )
        print(
            f"[ocr-cli] qr page {page.page_num}: {len(qr_blocks)} hit(s)",
            file=sys.stderr,
            flush=True,
        )

    result_path = output_dir / "qr_results.json"
    result_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    payload = {
        "success": True,
        "command": "qr-detect",
        "input": str(input_path),
        "output_dir": str(output_dir),
        "result_file": str(result_path),
        "count": len(results),
        "results": results,
    }
    return _json_print(payload)


def cmd_pdf2img(args: argparse.Namespace) -> int:
    from ocr.pdf_converter import pdf_to_pages

    input_path = _ensure_input_file(Path(args.input))
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[ocr-cli] pdf2img start: {input_path.name}", file=sys.stderr, flush=True)
    pages = pdf_to_pages(input_path, output_dir, dpi=args.dpi)
    payload = {
        "success": True,
        "command": "pdf2img",
        "input": str(input_path),
        "output_dir": str(output_dir),
        "total_pages": len(pages),
        "pages": [str(page.image_path) for page in pages],
    }
    return _json_print(payload)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AgentD managed OCR CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    health_parser = subparsers.add_parser("health", help="Service health check")
    health_parser.set_defaults(func=cmd_health)

    md_parser = subparsers.add_parser(
        "to-markdown",
        help="Convert a scanned PDF/image into a Markdown document",
    )
    md_parser.add_argument("--input", required=True, help="Input PDF or image path")
    md_parser.add_argument(
        "--output-markdown",
        required=True,
        help="Final markdown path inside the session workspace",
    )
    md_parser.add_argument(
        "--work-dir",
        help="Artifacts root directory; defaults to <output_dir>/<stem>_ocr",
    )
    md_parser.add_argument("--vlm-api", help="Override VLM API base URL")
    md_parser.add_argument("--vlm-model", help="Override VLM model name")
    md_parser.add_argument("--vlm-concurrent", type=int, help="Parallel VLM requests")
    md_parser.add_argument(
        "--vlm-profile",
        choices=["generic_vlm", "paddleocr_vl"],
        help="VLM prompt/profile. Use paddleocr_vl for PaddleOCR-VL document parsing services.",
    )
    md_parser.add_argument("--vlm-temperature", type=float, help="VLM sampling temperature; default 0.0 for OCR.")
    md_parser.add_argument("--vlm-timeout", type=float, help="VLM request timeout seconds.")
    md_parser.add_argument("--vlm-max-retries", type=int, help="VLM client max retries.")
    md_parser.add_argument("--vlm-max-tokens-table", type=int, help="Max output tokens for table blocks.")
    md_parser.add_argument(
        "--mode",
        choices=["ocr-only", "text-first", "hybrid"],
        default="ocr-only",
        help="Extraction mode. ocr-only preserves legacy behavior; hybrid uses PDF text layer for digital text blocks.",
    )
    md_parser.add_argument(
        "--text-layer-policy",
        choices=["auto", "force", "off"],
        default="auto",
        help="Reserved for hybrid PDF text-layer routing; currently auto/off are accepted for compatibility.",
    )
    md_parser.add_argument(
        "--ocr-regions",
        default="table,image,formula,unknown,uncovered",
        help="Reserved VLM region selector for hybrid mode.",
    )
    md_parser.add_argument(
        "--remove-headers-footers",
        choices=["auto", "off"],
        default="auto",
        help="Reserved header/footer suppression policy.",
    )
    md_parser.add_argument("--preserve-page-breaks", action="store_true", help="Reserved page break policy.")
    md_parser.add_argument(
        "--table-merge",
        choices=["simple", "grouped", "off"],
        default="simple",
        help="Reserved table continuation merge policy.",
    )
    md_parser.add_argument(
        "--emit-sidecar",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write result.blocks.json sidecar.",
    )
    md_parser.add_argument("--dpi", type=int, help="PDF render DPI")
    md_parser.add_argument("--conf", type=float, help="Layout confidence threshold")
    md_parser.add_argument("--imgsz", type=int, help="Layout model image size")
    md_parser.add_argument("--device", help="Layout device, e.g. cpu or cuda")
    md_parser.add_argument("--visualize", action="store_true", help="Generate layout overlays")
    md_parser.add_argument("--log", help="Optional log file path")
    md_parser.set_defaults(func=cmd_to_markdown)

    layout_parser = subparsers.add_parser("layout", help="Run layout detection only")
    layout_parser.add_argument("--input", required=True, help="Input PDF or image path")
    layout_parser.add_argument("--output-dir", required=True, help="Artifacts root directory")
    layout_parser.add_argument("--dpi", type=int, help="PDF render DPI")
    layout_parser.add_argument("--conf", type=float, help="Layout confidence threshold")
    layout_parser.add_argument("--imgsz", type=int, help="Layout model image size")
    layout_parser.add_argument("--device", help="Layout device, e.g. cpu or cuda")
    layout_parser.add_argument("--visualize", action="store_true", help="Generate layout overlays")
    layout_parser.set_defaults(func=cmd_layout)

    qr_parser = subparsers.add_parser("qr-detect", help="Detect QR codes in a PDF/image")
    qr_parser.add_argument("--input", required=True, help="Input PDF or image path")
    qr_parser.add_argument("--output-dir", required=True, help="Output directory")
    qr_parser.add_argument("--dpi", type=int, default=200, help="PDF render DPI")
    qr_parser.set_defaults(func=cmd_qr_detect)

    pdf_parser = subparsers.add_parser("pdf2img", help="Render PDF pages to PNG images")
    pdf_parser.add_argument("--input", required=True, help="Input PDF path")
    pdf_parser.add_argument("--output-dir", required=True, help="Output directory")
    pdf_parser.add_argument("--dpi", type=int, default=200, help="PDF render DPI")
    pdf_parser.set_defaults(func=cmd_pdf2img)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    command = getattr(args, "command", "unknown")
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"[ocr-cli] error: {exc}", file=sys.stderr, flush=True)
        return _json_error(command, str(exc))


if __name__ == "__main__":
    sys.exit(main())
