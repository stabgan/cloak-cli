"""Generate deterministic test images for effectiveness testing."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def generate_test_image(path: Path, width: int = 256, height: int = 256) -> Path:
    """Create a 256×256 PNG with geometric shapes and text overlay.

    The image contains:
    - White background
    - Red circle (center)
    - Blue rectangle (top-left)
    - Green triangle (bottom-right)
    - "TEST" text overlay

    Parameters
    ----------
    path : Path
        Output file path for the PNG.
    width : int
        Image width in pixels (default 256).
    height : int
        Image height in pixels (default 256).

    Returns
    -------
    Path
        The written file path.
    """
    path = Path(path)
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Red circle — centered
    cx, cy = width // 2, height // 2
    r = min(width, height) // 6
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 0, 0))

    # Blue rectangle — top-left quadrant
    draw.rectangle([10, 10, width // 3, height // 3], fill=(0, 0, 255))

    # Green triangle — bottom-right quadrant
    x0 = 2 * width // 3
    y0 = 2 * height // 3
    x1 = width - 10
    y1 = height - 10
    xm = (x0 + x1) // 2
    draw.polygon([(xm, y0), (x0, y1), (x1, y1)], fill=(0, 128, 0))

    # "TEST" text overlay
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size=max(width // 8, 16))
    except OSError:
        font = ImageFont.load_default()
    draw.text((width // 4, height // 2 - 10), "TEST", fill=(0, 0, 0), font=font)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(path), format="PNG")
    return path
