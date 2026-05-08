"""Main OCR pipeline: orchestrates all processing steps."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from .models import Document
from .pdf_converter import (
    pdf_to_pages,
    image_to_page,
    is_pdf,
    is_supported_file,
)
from .layout import detect_blocks, draw_detections
from .cross_page import analyze_cross_page
from .vlm import recognize_blocks
from .assembler import assemble_markdown
from .pdf_text import extract_pdf_text
from .sidecar import save_blocks_sidecar
from .text_alignment import attach_pdf_text_to_blocks, mark_unrecognized_blocks, select_blocks_for_vlm

console = Console()
logger = logging.getLogger("ocr")


def setup_logging(log_path: Path | None = None) -> None:
    """Configure file logging for background/long-running tasks."""
    logger.setLevel(logging.INFO)
    # Remove existing handlers to avoid duplicates
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    # Always add a stderr handler so logs also appear in terminal
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)


def collect_files(input_path: Path) -> list[Path]:
    """Collect all supported files from input path (file or directory)."""
    if input_path.is_file():
        if is_supported_file(input_path):
            return [input_path]
        else:
            console.print(f"[red]Unsupported file type: {input_path.suffix}[/red]")
            return []

    if input_path.is_dir():
        files = []
        for f in sorted(input_path.iterdir()):
            if f.is_file() and is_supported_file(f):
                files.append(f)
        if not files:
            console.print(f"[yellow]No supported files found in {input_path}[/yellow]")
        return files

    console.print(f"[red]Path not found: {input_path}[/red]")
    return []


def _init_doc(file_path: Path, output_base: Path, dpi: int = 200) -> Document:
    """Create Document and convert input to page images."""
    doc_name = file_path.stem
    doc_output = output_base / doc_name
    pages_dir = doc_output / "pages"

    doc = Document(source=file_path, output_dir=doc_output)

    if is_pdf(file_path):
        doc.pages = pdf_to_pages(file_path, pages_dir, dpi=dpi)
    else:
        doc.pages = [image_to_page(file_path, pages_dir)]

    return doc


def _save_manifest(doc: Document) -> None:
    """Save document manifest.json."""
    manifest_path = doc.output_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(doc.to_dict(), f, ensure_ascii=False, indent=2)


def _do_visualize(doc: Document) -> None:
    """Generate layout visualization images."""
    viz_dir = doc.output_dir / "visualize"
    for page in doc.pages:
        viz_path = viz_dir / f"page_{page.page_num:04d}_layout.png"
        draw_detections(page, viz_path)


def process_file_layout(
    file_path: Path,
    output_base: Path,
    dpi: int = 200,
    conf: float = 0.25,
    imgsz: int = 1024,
    device: str = "cpu",
    visualize: bool = False,
) -> Document:
    """Layout detection only: pages → blocks → cross-page analysis → manifest."""
    doc = _init_doc(file_path, output_base, dpi=dpi)
    detect_blocks(doc, conf=conf, imgsz=imgsz, device=device, table_split_profile=vlm_profile)
    analyze_cross_page(doc)
    if visualize:
        _do_visualize(doc)
    _save_manifest(doc)
    return doc


def process_file(
    file_path: Path,
    output_base: Path,
    dpi: int = 200,
    conf: float = 0.25,
    imgsz: int = 1024,
    device: str = "cpu",
    visualize: bool = False,
    vlm_api: str | None = None,
    vlm_model: str = "qwen-vl",
    vlm_api_key: str | None = None,
    vlm_concurrent: int = 4,
    mode: str = "ocr-only",
    emit_sidecar: bool = True,
    vlm_profile: str | None = None,
    vlm_temperature: float | None = None,
    vlm_timeout: float | None = None,
    vlm_max_retries: int | None = None,
    vlm_max_tokens_table: int | None = None,
) -> Document:
    """Full pipeline: pages → blocks → cross-page → VLM → Markdown."""
    if mode in {"hybrid", "text-first"}:
        return process_file_hybrid(
            file_path,
            output_base,
            dpi=dpi,
            conf=conf,
            imgsz=imgsz,
            device=device,
            visualize=visualize,
            vlm_api=vlm_api,
            vlm_model=vlm_model,
            vlm_api_key=vlm_api_key,
            vlm_concurrent=vlm_concurrent,
            mode=mode,
            emit_sidecar=emit_sidecar,
            vlm_profile=vlm_profile,
            vlm_temperature=vlm_temperature,
            vlm_timeout=vlm_timeout,
            vlm_max_retries=vlm_max_retries,
            vlm_max_tokens_table=vlm_max_tokens_table,
        )

    t0 = time.time()
    logger.info("Start: %s", file_path.name)

    doc = _init_doc(file_path, output_base, dpi=dpi)
    logger.info("  PDF→images: %d page(s) in %.1fs", len(doc.pages), time.time() - t0)

    t1 = time.time()
    detect_blocks(doc, conf=conf, imgsz=imgsz, device=device, table_split_profile=vlm_profile)
    block_count = sum(len(p.blocks) for p in doc.pages)
    logger.info("  Layout detection: %d block(s) in %.1fs", block_count, time.time() - t1)

    analyze_cross_page(doc)
    if visualize:
        _do_visualize(doc)

    if vlm_api:
        t2 = time.time()
        recognize_blocks(
            doc,
            api_base=vlm_api,
            model=vlm_model,
            api_key=vlm_api_key,
            max_concurrent=vlm_concurrent,
            profile=vlm_profile,
            temperature=vlm_temperature,
            timeout=vlm_timeout,
            max_retries=vlm_max_retries,
            max_tokens_table=vlm_max_tokens_table,
        )
        logger.info("  VLM recognition: %.1fs", time.time() - t2)
        assemble_markdown(doc)

    if emit_sidecar:
        save_blocks_sidecar(doc, mode="ocr-only")
    _save_manifest(doc)
    logger.info("  Done: %s (total %.1fs)", file_path.name, time.time() - t0)
    return doc


def process_file_hybrid(
    file_path: Path,
    output_base: Path,
    dpi: int = 200,
    conf: float = 0.25,
    imgsz: int = 1024,
    device: str = "cpu",
    visualize: bool = False,
    vlm_api: str | None = None,
    vlm_model: str = "qwen-vl",
    vlm_api_key: str | None = None,
    vlm_concurrent: int = 4,
    mode: str = "hybrid",
    emit_sidecar: bool = True,
    vlm_profile: str | None = None,
    vlm_temperature: float | None = None,
    vlm_timeout: float | None = None,
    vlm_max_retries: int | None = None,
    vlm_max_tokens_table: int | None = None,
) -> Document:
    """Hybrid pipeline: PDF text layer for text blocks, VLM for special blocks."""
    t0 = time.time()
    logger.info("Start: %s mode=%s", file_path.name, mode)

    doc = _init_doc(file_path, output_base, dpi=dpi)
    doc.metadata["mode"] = mode
    logger.info("  PDF/image→pages: %d page(s) in %.1fs", len(doc.pages), time.time() - t0)

    t1 = time.time()
    detect_blocks(doc, conf=conf, imgsz=imgsz, device=device, table_split_profile=vlm_profile)
    block_count = sum(len(p.blocks) for p in doc.pages)
    logger.info("  Layout detection: %d block(s) in %.1fs", block_count, time.time() - t1)

    if is_pdf(file_path):
        t_text = time.time()
        pdf_text = extract_pdf_text(file_path, dpi=dpi)
        attach_pdf_text_to_blocks(doc, pdf_text)
        logger.info(
            "  PDF text layer: %d pdf_text block(s) in %.1fs",
            doc.metadata.get("pdf_text_blocks", 0),
            time.time() - t_text,
        )
    else:
        for page in doc.pages:
            page.metadata["text_layer_available"] = False

    analyze_cross_page(doc)
    if visualize:
        _do_visualize(doc)

    selected_blocks = select_blocks_for_vlm(doc, mode=mode)
    if selected_blocks and vlm_api and mode != "text-first":
        t2 = time.time()
        recognize_blocks(
            doc,
            api_base=vlm_api,
            model=vlm_model,
            api_key=vlm_api_key,
            max_concurrent=vlm_concurrent,
            blocks=selected_blocks,
            profile=vlm_profile,
            temperature=vlm_temperature,
            timeout=vlm_timeout,
            max_retries=vlm_max_retries,
            max_tokens_table=vlm_max_tokens_table,
        )
        logger.info("  VLM recognition: %d block(s) in %.1fs", len(selected_blocks), time.time() - t2)
    else:
        if selected_blocks and not vlm_api:
            for block in selected_blocks:
                block.metadata["content_source"] = "skipped_vlm_unavailable"
        mark_unrecognized_blocks(doc)

    assemble_markdown(doc)
    if emit_sidecar:
        save_blocks_sidecar(doc, mode=mode)
    _save_manifest(doc)
    logger.info("  Done: %s (total %.1fs)", file_path.name, time.time() - t0)
    return doc


def run_pipeline(
    input_path: Path,
    output_dir: Path,
    dpi: int = 200,
    conf: float = 0.25,
    imgsz: int = 1024,
    device: str = "cpu",
    visualize: bool = False,
    vlm_api: str | None = None,
    vlm_model: str = "qwen-vl",
    vlm_api_key: str | None = None,
    vlm_concurrent: int = 4,
    log_file: Path | None = None,
    mode: str = "ocr-only",
    emit_sidecar: bool = True,
    vlm_profile: str | None = None,
    vlm_temperature: float | None = None,
    vlm_timeout: float | None = None,
    vlm_max_retries: int | None = None,
    vlm_max_tokens_table: int | None = None,
) -> list[Document]:
    """Run the full OCR pipeline on one or more files."""
    files = collect_files(input_path)
    if not files:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)

    # Setup file logging (defaults to output_dir/ocr.log)
    log_path = log_file or (output_dir / "ocr.log")
    setup_logging(log_path)
    logger.info("=" * 60)
    logger.info("OCR Pipeline started: %d file(s), output=%s", len(files), output_dir)
    logger.info("Config: dpi=%d, conf=%.2f, mode=%s, vlm=%s", dpi, conf, mode, vlm_api or "disabled")

    t_start = time.time()
    console.print(f"[bold]Processing {len(files)} file(s)[/bold]")
    documents: list[Document] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("OCR Processing", total=len(files))

        for i, file_path in enumerate(files, 1):
            progress.update(task, description=f"Processing {file_path.name}")
            logger.info("[%d/%d] %s", i, len(files), file_path.name)
            doc = process_file(
                file_path, output_dir,
                dpi=dpi, conf=conf, imgsz=imgsz,
                device=device, visualize=visualize,
                vlm_api=vlm_api, vlm_model=vlm_model,
                vlm_api_key=vlm_api_key,
                vlm_concurrent=vlm_concurrent,
                mode=mode,
                emit_sidecar=emit_sidecar,
                vlm_profile=vlm_profile,
                vlm_temperature=vlm_temperature,
                vlm_timeout=vlm_timeout,
                vlm_max_retries=vlm_max_retries,
                vlm_max_tokens_table=vlm_max_tokens_table,
            )
            documents.append(doc)
            block_count = sum(len(p.blocks) for p in doc.pages)
            console.print(
                f"  [green]✓[/green] {file_path.name} → "
                f"{len(doc.pages)} page(s), {block_count} block(s)"
            )
            progress.advance(task)

    elapsed = time.time() - t_start
    logger.info("Pipeline finished: %d file(s) in %.1fs", len(files), elapsed)
    logger.info("Output: %s", output_dir)
    console.print(f"\n[bold green]Done![/bold green] Output: {output_dir}")
    return documents
