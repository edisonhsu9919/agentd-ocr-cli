"""Data models for the OCR pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class BlockType(str, Enum):
    """Content block types detected by layout analysis."""
    TEXT = "text"
    TITLE = "title"
    IMAGE = "image"
    TABLE = "table"
    TABLE_CELL = "table_cell"
    FORMULA = "formula"
    CAPTION = "caption"
    HEADER = "header"
    FOOTER = "footer"
    REFERENCE = "reference"
    QRCODE = "qrcode"
    UNCOVERED = "uncovered"
    UNKNOWN = "unknown"


@dataclass
class BBox:
    """Bounding box in pixel coordinates (x1, y1, x2, y2)."""
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    def to_dict(self) -> dict:
        return {"x1": self.x1, "y1": self.y1, "x2": self.x2, "y2": self.y2}


@dataclass
class Block:
    """A detected content block within a page."""
    index: int                          # Reading order index
    block_type: BlockType               # Block classification
    bbox: BBox                          # Bounding box
    confidence: float                   # Detection confidence [0, 1]
    image_path: Path | None = None      # Cropped block image path
    content: str = ""                   # Recognized text / description
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "type": self.block_type.value,
            "bbox": self.bbox.to_dict(),
            "confidence": round(self.confidence, 4),
            "image": str(self.image_path) if self.image_path else None,
            "content": self.content,
            "metadata": self.metadata,
        }


@dataclass
class Page:
    """A single page (from PDF or standalone image)."""
    page_num: int                       # 1-based page number
    image_path: Path                    # Full page image path
    width: int = 0                      # Image width in pixels
    height: int = 0                     # Image height in pixels
    blocks: list[Block] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "page": self.page_num,
            "image": str(self.image_path),
            "size": {"width": self.width, "height": self.height},
            "blocks": [b.to_dict() for b in self.blocks],
            "metadata": self.metadata,
        }


@dataclass
class Document:
    """A complete document (one input file)."""
    source: Path                        # Original input file path
    pages: list[Page] = field(default_factory=list)
    output_dir: Path | None = None      # Output directory for this document
    metadata: dict = field(default_factory=dict)

    @property
    def total_blocks(self) -> int:
        return sum(len(p.blocks) for p in self.pages)

    def to_dict(self) -> dict:
        return {
            "source": str(self.source),
            "total_pages": len(self.pages),
            "total_blocks": self.total_blocks,
            "metadata": self.metadata,
            "pages": [p.to_dict() for p in self.pages],
        }
