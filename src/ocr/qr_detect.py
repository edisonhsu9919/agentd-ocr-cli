"""QR code detection and decoding using OpenCV."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .models import Block, BlockType, BBox, Page


def detect_qrcodes(
    page: Page,
    qr_dir: Path,
    padding: int = 10,
) -> list[Block]:
    """Detect QR codes in a page image.

    Args:
        page: Page object with image_path set.
        qr_dir: Directory to save cropped QR code images.
        padding: Pixel padding around detected QR bounding box.

    Returns:
        List of QRCODE blocks with decoded content in metadata.
    """
    img_cv = cv2.imread(str(page.image_path))
    if img_cv is None:
        return []

    detector = cv2.QRCodeDetector()
    retval, decoded_info, points, straight_qrcode = detector.detectAndDecodeMulti(img_cv)

    if not retval or points is None:
        return []

    qr_dir.mkdir(parents=True, exist_ok=True)
    pil_img = Image.open(page.image_path)
    blocks: list[Block] = []

    for i, (pts, decoded) in enumerate(zip(points, decoded_info)):
        # pts is Nx2 array of corner points
        xs = pts[:, 0]
        ys = pts[:, 1]
        x1 = max(0, int(np.min(xs)) - padding)
        y1 = max(0, int(np.min(ys)) - padding)
        x2 = min(page.width, int(np.max(xs)) + padding)
        y2 = min(page.height, int(np.max(ys)) + padding)

        # Crop and save
        cropped = pil_img.crop((x1, y1, x2, y2))
        qr_path = qr_dir / f"qr_{i:04d}.png"
        cropped.save(str(qr_path))

        blocks.append(Block(
            index=0,
            block_type=BlockType.QRCODE,
            bbox=BBox(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2)),
            confidence=1.0,
            image_path=qr_path,
            metadata={"decoded": decoded if decoded else ""},
        ))

    pil_img.close()
    return blocks


def decode_qrcode(image_path: Path) -> str | None:
    """Decode a single QR code image. Utility for later use.

    Args:
        image_path: Path to a QR code image.

    Returns:
        Decoded string or None if decoding fails.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        return None

    detector = cv2.QRCodeDetector()
    data, _, _ = detector.detectAndDecode(img)
    return data if data else None
