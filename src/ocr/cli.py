"""CLI entry point for the OCR toolkit.

Subcommands:
    pipeline   — Full OCR: layout → QR → VLM → Markdown
    layout     — Layout detection only (blocks + manifest)
    qr-detect  — Detect QR codes in image, crop and save
    qr-decode  — Decode a single QR code image
    recognize  — VLM recognition on pre-split blocks (from manifest)
    assemble   — Assemble Markdown from a recognized manifest
    pdf2img    — Convert PDF pages to images
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _add_output_arg(parser: argparse.ArgumentParser) -> None:
    """Add the common -o/--output argument."""
    parser.add_argument(
        "-o", "--output",
        type=Path,
        required=True,
        help="Output directory (agent should set this to session working dir)",
    )


# ── pipeline ──────────────────────────────────────────────

def cmd_pipeline(args: argparse.Namespace) -> int:
    from .pipeline import run_pipeline

    log_file = args.log.resolve() if args.log else None
    run_pipeline(
        args.input.resolve(),
        args.output.resolve(),
        dpi=args.dpi,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        visualize=args.visualize,
        vlm_api=args.vlm_api,
        vlm_model=args.vlm_model,
        vlm_concurrent=args.vlm_concurrent,
        log_file=log_file,
    )
    return 0


# ── layout ────────────────────────────────────────────────

def cmd_layout(args: argparse.Namespace) -> int:
    from .pipeline import collect_files, process_file_layout

    input_path = args.input.resolve()
    output_dir = args.output.resolve()
    files = collect_files(input_path)
    if not files:
        return 1

    from rich.console import Console
    console = Console()
    console.print(f"[bold]Layout detection: {len(files)} file(s)[/bold]")

    for f in files:
        doc = process_file_layout(
            f, output_dir,
            dpi=args.dpi, conf=args.conf,
            imgsz=args.imgsz, device=args.device,
            visualize=args.visualize,
        )
        block_count = sum(len(p.blocks) for p in doc.pages)
        console.print(f"  [green]✓[/green] {f.name} → {len(doc.pages)} page(s), {block_count} block(s)")

    console.print(f"[bold green]Done![/bold green] Output: {output_dir}")
    return 0


# ── qr-detect ─────────────────────────────────────────────

def cmd_qr_detect(args: argparse.Namespace) -> int:
    from .pdf_converter import is_pdf, pdf_to_pages, image_to_page
    from .qr_detect import detect_qrcodes

    input_path = args.input.resolve()
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Convert input to pages
    pages_dir = output_dir / "pages"
    if is_pdf(input_path):
        pages = pdf_to_pages(input_path, pages_dir, dpi=args.dpi)
    else:
        pages = [image_to_page(input_path, pages_dir)]

    results = []
    for page in pages:
        qr_dir = output_dir / "qr" / f"page_{page.page_num:04d}"
        qr_blocks = detect_qrcodes(page, qr_dir)
        for b in qr_blocks:
            entry = {
                "page": page.page_num,
                "bbox": b.bbox.to_dict(),
                "decoded": b.metadata.get("decoded", ""),
                "image": str(b.image_path),
            }
            results.append(entry)
            print(f"QR #{len(results)}: {entry['decoded'][:100] or '(decode failed)'}")

    # Save results
    result_path = output_dir / "qr_results.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    if not results:
        print("No QR codes found.")
    else:
        print(f"\nFound {len(results)} QR code(s). Results: {result_path}")
    return 0


# ── qr-decode ─────────────────────────────────────────────

def cmd_qr_decode(args: argparse.Namespace) -> int:
    from .qr_detect import decode_qrcode

    result = decode_qrcode(args.input.resolve())
    if result:
        print(result)
    else:
        print("Failed to decode QR code.", file=sys.stderr)
        return 1
    return 0


# ── recognize ─────────────────────────────────────────────

def cmd_recognize(args: argparse.Namespace) -> int:
    from .models import Document, Page, Block, BlockType, BBox
    from .vlm import recognize_blocks
    from .assembler import assemble_markdown

    manifest_path = args.manifest.resolve()
    if not manifest_path.exists():
        print(f"Error: {manifest_path} not found", file=sys.stderr)
        return 1

    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Rebuild Document from manifest
    doc = Document(
        source=Path(data["source"]),
        output_dir=manifest_path.parent,
    )
    for pd in data["pages"]:
        page = Page(
            page_num=pd["page"],
            image_path=Path(pd["image"]),
            width=pd["size"]["width"],
            height=pd["size"]["height"],
        )
        for bd in pd["blocks"]:
            page.blocks.append(Block(
                index=bd["index"],
                block_type=BlockType(bd["type"]),
                bbox=BBox(**bd["bbox"]),
                confidence=bd["confidence"],
                image_path=Path(bd["image"]) if bd.get("image") else None,
                content=bd.get("content", ""),
                metadata=bd.get("metadata", {}),
            ))
        doc.pages.append(page)

    # Run VLM recognition
    recognize_blocks(
        doc,
        api_base=args.vlm_api,
        model=args.vlm_model,
        max_concurrent=args.vlm_concurrent,
    )

    # Assemble Markdown
    assemble_markdown(doc)

    # Update manifest with recognized content
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(doc.to_dict(), f, ensure_ascii=False, indent=2)

    print(f"Done! Markdown: {doc.output_dir / 'result.md'}")
    return 0


# ── assemble ──────────────────────────────────────────────

def cmd_assemble(args: argparse.Namespace) -> int:
    from .models import Document, Page, Block, BlockType, BBox
    from .assembler import assemble_markdown

    manifest_path = args.manifest.resolve()
    if not manifest_path.exists():
        print(f"Error: {manifest_path} not found", file=sys.stderr)
        return 1

    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    doc = Document(
        source=Path(data["source"]),
        output_dir=manifest_path.parent,
    )
    for pd in data["pages"]:
        page = Page(
            page_num=pd["page"],
            image_path=Path(pd["image"]),
            width=pd["size"]["width"],
            height=pd["size"]["height"],
        )
        for bd in pd["blocks"]:
            page.blocks.append(Block(
                index=bd["index"],
                block_type=BlockType(bd["type"]),
                bbox=BBox(**bd["bbox"]),
                confidence=bd["confidence"],
                image_path=Path(bd["image"]) if bd.get("image") else None,
                content=bd.get("content", ""),
                metadata=bd.get("metadata", {}),
            ))
        doc.pages.append(page)

    md = assemble_markdown(doc)
    print(md)
    return 0


# ── pdf2img ───────────────────────────────────────────────

def cmd_pdf2img(args: argparse.Namespace) -> int:
    from .pdf_converter import pdf_to_pages

    input_path = args.input.resolve()
    output_dir = args.output.resolve()

    if input_path.suffix.lower() != ".pdf":
        print(f"Error: {input_path} is not a PDF", file=sys.stderr)
        return 1

    pages = pdf_to_pages(input_path, output_dir, dpi=args.dpi)
    for p in pages:
        print(f"Page {p.page_num}: {p.image_path} ({p.width}x{p.height})")
    print(f"\n{len(pages)} page(s) saved to {output_dir}")
    return 0


# ── main parser ───────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ocr",
        description="OCR Toolkit: layout detection, QR detection, VLM recognition",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- pipeline ---
    p_pipe = sub.add_parser("pipeline", help="Full OCR pipeline: layout → QR → VLM → Markdown")
    p_pipe.add_argument("input", type=Path, help="Input file or directory")
    _add_output_arg(p_pipe)
    p_pipe.add_argument("--dpi", type=int, default=200)
    p_pipe.add_argument("--conf", type=float, default=0.25)
    p_pipe.add_argument("--imgsz", type=int, default=1024)
    p_pipe.add_argument("--device", type=str, default="cpu")
    p_pipe.add_argument("--visualize", action="store_true")
    p_pipe.add_argument("--vlm-api", type=str, default=None, help="VLM API base URL (skip VLM if not set)")
    p_pipe.add_argument("--vlm-model", type=str, default="qwen-vl")
    p_pipe.add_argument("--vlm-concurrent", type=int, default=4)
    p_pipe.add_argument("--log", type=Path, default=None, help="Log file path (default: <output_dir>/ocr.log)")
    p_pipe.set_defaults(func=cmd_pipeline)

    # --- layout ---
    p_layout = sub.add_parser("layout", help="Layout detection only (blocks + manifest)")
    p_layout.add_argument("input", type=Path, help="Input file or directory")
    _add_output_arg(p_layout)
    p_layout.add_argument("--dpi", type=int, default=200)
    p_layout.add_argument("--conf", type=float, default=0.25)
    p_layout.add_argument("--imgsz", type=int, default=1024)
    p_layout.add_argument("--device", type=str, default="cpu")
    p_layout.add_argument("--visualize", action="store_true")
    p_layout.set_defaults(func=cmd_layout)

    # --- qr-detect ---
    p_qrd = sub.add_parser("qr-detect", help="Detect QR codes in image/PDF")
    p_qrd.add_argument("input", type=Path, help="Input image or PDF")
    _add_output_arg(p_qrd)
    p_qrd.add_argument("--dpi", type=int, default=200)
    p_qrd.set_defaults(func=cmd_qr_detect)

    # --- qr-decode ---
    p_qrdec = sub.add_parser("qr-decode", help="Decode a single QR code image")
    p_qrdec.add_argument("input", type=Path, help="QR code image file")
    p_qrdec.set_defaults(func=cmd_qr_decode)

    # --- recognize ---
    p_rec = sub.add_parser("recognize", help="VLM recognition on pre-split blocks")
    p_rec.add_argument("manifest", type=Path, help="Path to manifest.json from layout step")
    p_rec.add_argument("--vlm-api", type=str, required=True, help="VLM API base URL")
    p_rec.add_argument("--vlm-model", type=str, default="qwen-vl")
    p_rec.add_argument("--vlm-concurrent", type=int, default=4)
    p_rec.set_defaults(func=cmd_recognize)

    # --- assemble ---
    p_asm = sub.add_parser("assemble", help="Assemble Markdown from recognized manifest")
    p_asm.add_argument("manifest", type=Path, help="Path to manifest.json with content")
    p_asm.set_defaults(func=cmd_assemble)

    # --- pdf2img ---
    p_pdf = sub.add_parser("pdf2img", help="Convert PDF pages to images")
    p_pdf.add_argument("input", type=Path, help="Input PDF file")
    _add_output_arg(p_pdf)
    p_pdf.add_argument("--dpi", type=int, default=200)
    p_pdf.set_defaults(func=cmd_pdf2img)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # Validate input exists (for commands that have it)
    if hasattr(args, "input") and not args.input.resolve().exists():
        print(f"Error: {args.input} does not exist", file=sys.stderr)
        return 1

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
