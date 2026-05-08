"""Layout detection using DocLayout-YOLO."""

from __future__ import annotations

import os
from pathlib import Path

from PIL import Image

from .models import Block, BlockType, BBox, Document, Page

# DocLayout-YOLO class index → BlockType mapping
_CLASS_MAP: dict[int, BlockType] = {
    0: BlockType.TITLE,
    1: BlockType.TEXT,
    2: BlockType.UNKNOWN,      # "abandon" — background/noise
    3: BlockType.IMAGE,        # "figure"
    4: BlockType.CAPTION,      # "figure_caption"
    5: BlockType.TABLE,
    6: BlockType.CAPTION,      # "table_caption"
    7: BlockType.FOOTER,       # "table_footnote"
    8: BlockType.FORMULA,      # "isolate_formula"
    9: BlockType.CAPTION,      # "formula_caption"
}

# Classes to skip (noise / background)
_SKIP_CLASSES = {2}

# Singleton model cache
_model = None
_DEFAULT_MODEL_FILENAME = "doclayout_yolo_docstructbench_imgsz1024.pt"


def _resolve_model_path() -> str:
    """Resolve the DocLayout-YOLO weight path.

    Resolution order:

    1. ``OCR_LAYOUT_MODEL_PATH`` explicit file path
    2. Service-local default ``<service_root>/models/<filename>``
    3. Hugging Face download fallback
    """
    explicit_path = os.environ.get("OCR_LAYOUT_MODEL_PATH", "").strip()
    if explicit_path:
        p = Path(explicit_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(
                f"OCR_LAYOUT_MODEL_PATH does not exist or is not a file: {p}"
            )
        return str(p)

    service_root = Path(__file__).resolve().parents[2]
    bundled_path = service_root / "models" / _DEFAULT_MODEL_FILENAME
    if bundled_path.is_file():
        return str(bundled_path)

    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id="juliozhao/DocLayout-YOLO-DocStructBench",
        filename=_DEFAULT_MODEL_FILENAME,
    )


def _get_model():
    """Load DocLayout-YOLO model (cached singleton)."""
    global _model
    if _model is not None:
        return _model

    from doclayout_yolo import YOLOv10
    model_path = _resolve_model_path()
    _model = YOLOv10(model_path)
    return _model


def detect_blocks_on_page(
    page: Page,
    blocks_dir: Path,
    conf: float = 0.25,
    imgsz: int = 1024,
    device: str = "cpu",
    table_split_profile: str | None = None,
) -> list[Block]:
    """Run layout detection on a single page image.

    Args:
        page: Page object with image_path set.
        blocks_dir: Directory to save cropped block images.
        conf: Minimum confidence threshold.
        imgsz: Input image size for the model.
        device: Inference device ("cpu", "cuda:0", "mps").

    Returns:
        List of Block objects sorted by reading order.
    """
    model = _get_model()
    results = model.predict(
        str(page.image_path),
        imgsz=imgsz,
        conf=conf,
        device=device,
        verbose=False,
    )

    if not results or len(results) == 0:
        return []

    det = results[0]
    boxes = det.boxes
    if boxes is None or len(boxes) == 0:
        return []

    blocks_dir.mkdir(parents=True, exist_ok=True)
    img = Image.open(page.image_path)

    raw_blocks: list[Block] = []
    for i in range(len(boxes)):
        cls_id = int(boxes.cls[i].item())
        if cls_id in _SKIP_CLASSES:
            continue

        x1, y1, x2, y2 = boxes.xyxy[i].tolist()
        conf_score = boxes.conf[i].item()
        block_type = _CLASS_MAP.get(cls_id, BlockType.UNKNOWN)

        # Clamp to image bounds
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(page.width, x2)
        y2 = min(page.height, y2)

        bbox = BBox(x1=x1, y1=y1, x2=x2, y2=y2)

        # Crop and save block image
        cropped = img.crop((int(x1), int(y1), int(x2), int(y2)))
        block_path = blocks_dir / f"block_{i:04d}_{block_type.value}.png"
        cropped.save(str(block_path))

        raw_blocks.append(Block(
            index=0,  # Will be set by reading order
            block_type=block_type,
            bbox=bbox,
            confidence=conf_score,
            image_path=block_path,
        ))

    img.close()

    # Detect QR codes (save to separate qr/ dir)
    from .qr_detect import detect_qrcodes
    qr_dir = blocks_dir.parent.parent / "qr" / f"page_{page.page_num:04d}"
    qr_blocks = detect_qrcodes(page, qr_dir)

    # QR codes count as covered area for uncovered detection
    all_covered = raw_blocks + qr_blocks

    # Analyze tables: keep whole or split into row strips for large tables
    from .table_split import analyze_table
    expanded_blocks: list[Block] = []
    for block in raw_blocks:
        if block.block_type == BlockType.TABLE:
            strips = analyze_table(block, blocks_dir, profile=table_split_profile)
            expanded_blocks.extend(strips)
        else:
            expanded_blocks.append(block)

    # Add QR blocks
    expanded_blocks.extend(qr_blocks)

    # Detect uncovered regions (excludes QR areas too)
    from .uncovered import detect_uncovered_regions
    uncovered = detect_uncovered_regions(page, all_covered, blocks_dir)
    expanded_blocks.extend(uncovered)

    # Sort by reading order and assign indices
    from .reading_order import sort_reading_order
    sorted_blocks = sort_reading_order(expanded_blocks, page.width)
    for idx, block in enumerate(sorted_blocks):
        block.index = idx

    return sorted_blocks


def detect_blocks(
    doc: Document,
    conf: float = 0.25,
    imgsz: int = 1024,
    device: str = "cpu",
    table_split_profile: str | None = None,
) -> None:
    """Run layout detection on all pages of a document (in-place).

    Args:
        doc: Document object with pages populated.
        conf: Minimum confidence threshold.
        imgsz: Input image size for the model.
        device: Inference device.
    """
    for page in doc.pages:
        blocks_dir = doc.output_dir / "blocks" / f"page_{page.page_num:04d}"
        page.blocks = detect_blocks_on_page(
            page, blocks_dir, conf=conf, imgsz=imgsz, device=device, table_split_profile=table_split_profile,
        )


def draw_detections(page: Page, output_path: Path) -> None:
    """Draw detection boxes and reading order on the page image.

    Args:
        page: Page with blocks detected.
        output_path: Path to save the annotated image.
    """
    from PIL import ImageDraw, ImageFont

    img = Image.open(page.image_path).copy()
    draw = ImageDraw.Draw(img)

    # Color map per block type
    colors = {
        BlockType.TITLE: "#FF4444",
        BlockType.TEXT: "#4488FF",
        BlockType.IMAGE: "#44BB44",
        BlockType.TABLE: "#FF8800",
        BlockType.TABLE_CELL: "#FFAA44",
        BlockType.FORMULA: "#AA44FF",
        BlockType.CAPTION: "#888888",
        BlockType.HEADER: "#00AAAA",
        BlockType.FOOTER: "#AA8866",
        BlockType.REFERENCE: "#666666",
        BlockType.QRCODE: "#00FF00",
        BlockType.UNCOVERED: "#FF00FF",
        BlockType.UNKNOWN: "#CCCCCC",
    }

    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 18)
    except (OSError, IOError):
        font = ImageFont.load_default()

    for block in page.blocks:
        color = colors.get(block.block_type, "#CCCCCC")
        bbox = block.bbox

        # Draw box
        draw.rectangle(
            [bbox.x1, bbox.y1, bbox.x2, bbox.y2],
            outline=color, width=2,
        )

        # Label: index + type + confidence
        label = f"{block.index} {block.block_type.value} {block.confidence:.2f}"
        draw.text(
            (bbox.x1 + 4, bbox.y1 + 2),
            label, fill=color, font=font,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(output_path))
    img.close()
