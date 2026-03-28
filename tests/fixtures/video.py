"""Generate deterministic test video for effectiveness testing."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def generate_test_video(path: Path, duration: float = 2.0, fps: int = 30) -> Path:
    """Create an MP4 with gradient animation frames.

    Each frame is a colour gradient that shifts hue over time, producing a
    smooth animated sequence.

    Parameters
    ----------
    path : Path
        Output file path for the MP4.
    duration : float
        Duration in seconds (default 2.0).
    fps : int
        Frames per second (default 30).

    Returns
    -------
    Path
        The written file path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    width, height = 256, 256
    n_frames = int(duration * fps)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))

    for i in range(n_frames):
        t = i / max(n_frames - 1, 1)  # 0 → 1

        # Horizontal gradient that shifts colour over time
        x = np.linspace(0, 1, width, dtype=np.float32)
        y = np.linspace(0, 1, height, dtype=np.float32)
        xv, yv = np.meshgrid(x, y)

        r = np.clip((xv + t) % 1.0 * 255, 0, 255).astype(np.uint8)
        g = np.clip((yv + t * 0.5) % 1.0 * 255, 0, 255).astype(np.uint8)
        b = np.clip(((1 - xv) + t * 0.3) % 1.0 * 255, 0, 255).astype(np.uint8)

        frame = np.stack([b, g, r], axis=-1)  # OpenCV uses BGR
        writer.write(frame)

    writer.release()
    return path
