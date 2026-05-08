"""PDF to images conversion using PyMuPDF."""

from __future__ import annotations

from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image

from .models import Page

# Default rendering DPI
DEFAULT_DPI = 200


def pdf_to_pages(pdf_path: Path, output_dir: Path, dpi: int = DEFAULT_DPI) -> list[Page]:
    """Convert each page of a PDF to a PNG image.

    Args:
        pdf_path: Path to the PDF file.
        output_dir: Directory to save page images.
        dpi: Rendering resolution.

    Returns:
        List of Page objects with image paths and dimensions.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    zoom = dpi / 72  # PyMuPDF default is 72 DPI
    matrix = fitz.Matrix(zoom, zoom)

    pages: list[Page] = []
    doc = fitz.open(str(pdf_path))
    try:
        for i, fitz_page in enumerate(doc):
            page_num = i + 1
            pix = fitz_page.get_pixmap(matrix=matrix, alpha=False)
            image_path = output_dir / f"page_{page_num:04d}.png"
            pix.save(str(image_path))

            pages.append(Page(
                page_num=page_num,
                image_path=image_path,
                width=pix.width,
                height=pix.height,
            ))
    finally:
        doc.close()

    return pages


def image_to_page(image_path: Path, output_dir: Path, page_num: int = 1) -> Page:
    """Load a standalone image as a single Page.

    Normalizes the image to PNG format if needed.

    Args:
        image_path: Path to the image file (PNG, JPG, etc.).
        output_dir: Directory to save the normalized image.
        page_num: Page number to assign.

    Returns:
        A Page object.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    img = Image.open(image_path)

    # Convert to RGB if needed (handles RGBA, palette, etc.)
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    # Save as PNG for consistency
    normalized_path = output_dir / f"page_{page_num:04d}.png"
    img.save(str(normalized_path), format="PNG")

    return Page(
        page_num=page_num,
        image_path=normalized_path,
        width=img.width,
        height=img.height,
    )


SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}
SUPPORTED_PDF_EXT = ".pdf"


def is_supported_file(path: Path) -> bool:
    """Check if a file is a supported input type."""
    ext = path.suffix.lower()
    return ext == SUPPORTED_PDF_EXT or ext in SUPPORTED_IMAGE_EXTS


def is_pdf(path: Path) -> bool:
    """Check if a file is a PDF."""
    return path.suffix.lower() == SUPPORTED_PDF_EXT
