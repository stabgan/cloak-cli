"""File discovery, format detection, and I/O for all supported modalities."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Callable

import pandas as pd

from cloak.exceptions import UnsupportedFormatError

# ---------------------------------------------------------------------------
# Supported extensions per modality
# ---------------------------------------------------------------------------

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg"}
TEXT_EXTENSIONS = {".md", ".txt", ".rst", ".html"}
TABULAR_EXTENSIONS = {".csv", ".parquet", ".tsv", ".json"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

_MODALITY_EXTENSIONS: dict[str, set[str]] = {
    "audio": AUDIO_EXTENSIONS,
    "text": TEXT_EXTENSIONS,
    "tabular": TABULAR_EXTENSIONS,
    "image": IMAGE_EXTENSIONS,
    "video": VIDEO_EXTENSIONS,
}


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

def _validate_path(path: Path) -> Path:
    """Resolve *path* and reject traversal attempts.

    Raises:
        ValueError: If the resolved path escapes via ``..`` components.
    """
    resolved = path.resolve()
    # Reject paths that contain '..' in their *original* parts – this catches
    # explicit traversal attempts even when resolve() normalises them away.
    if ".." in path.parts:
        raise ValueError(
            f"Path traversal detected: '{path}' contains '..' components"
        )
    return resolved


def discover_files(path: Path, modality: str) -> list[Path]:
    """Return files matching *modality* under *path*.

    If *path* is a single file its extension is validated and ``[path]`` is
    returned.  If *path* is a directory every file whose suffix matches the
    modality's extension set is collected.

    Raises:
        UnsupportedFormatError: When a single-file path has an unsupported
            extension for the requested modality.
        FileNotFoundError: When *path* does not exist.
        ValueError: On path-traversal attempts.
    """
    resolved = _validate_path(path)
    extensions = _MODALITY_EXTENSIONS.get(modality)
    if extensions is None:
        raise ValueError(f"Unknown modality: {modality!r}")

    if not resolved.exists():
        raise FileNotFoundError(f"Path does not exist: {resolved}")

    if resolved.is_file():
        if resolved.suffix.lower() not in extensions:
            supported = ", ".join(sorted(extensions))
            raise UnsupportedFormatError(
                f"Unsupported extension '{resolved.suffix}' for {modality} modality. "
                f"Supported formats: {supported}"
            )
        return [resolved]

    # Directory – glob for matching extensions
    found: list[Path] = []
    for ext in sorted(extensions):
        found.extend(sorted(resolved.glob(f"*{ext}")))
    return sorted(set(found))


# ---------------------------------------------------------------------------
# Audio I/O
# ---------------------------------------------------------------------------

def load_audio(path: Path, sample_rate: int = 16000):
    """Load an audio file as a 1-D float32 tensor resampled to *sample_rate*.

    Uses ``soundfile`` for WAV/FLAC and ``torchaudio`` for MP3/OGG.

    Returns:
        torch.Tensor: 1-D float32 tensor with values in [-1, 1].
    """
    import torch

    resolved = _validate_path(path)
    suffix = resolved.suffix.lower()

    if suffix in {".wav", ".flac"}:
        import soundfile as sf

        data, orig_sr = sf.read(str(resolved), dtype="float32", always_2d=True)
        # data shape: (samples, channels) – convert to mono
        waveform = torch.from_numpy(data.mean(axis=1))  # mono mix
        if orig_sr != sample_rate:
            waveform = _resample(waveform, orig_sr, sample_rate)
    elif suffix in {".mp3", ".ogg"}:
        try:
            import torchaudio

            waveform, orig_sr = torchaudio.load(str(resolved))
            # waveform shape: (channels, samples) – convert to mono
            waveform = waveform.mean(dim=0)
            if orig_sr != sample_rate:
                waveform = torchaudio.functional.resample(
                    waveform, orig_sr, sample_rate
                )
        except ImportError as exc:
            raise ImportError(
                f"torchaudio is required to load {suffix} files. "
                "Install it with: pip install torchaudio"
            ) from exc
    else:
        supported = ", ".join(sorted(AUDIO_EXTENSIONS))
        raise UnsupportedFormatError(
            f"Unsupported audio extension '{suffix}'. Supported: {supported}"
        )

    # Ensure float32 and clamp to [-1, 1]
    waveform = waveform.to(torch.float32).clamp(-1.0, 1.0)
    return waveform


def save_audio(
    waveform, path: Path, sample_rate: int = 16000
) -> None:
    """Save a 1-D waveform tensor to an audio file, preserving format.

    Uses ``soundfile`` for WAV/FLAC and ``torchaudio`` for MP3/OGG.
    """
    resolved = _validate_path(path)
    suffix = resolved.suffix.lower()

    if suffix in {".wav", ".flac"}:
        import soundfile as sf

        sf.write(str(resolved), waveform.detach().cpu().numpy(), sample_rate)
    elif suffix in {".mp3", ".ogg"}:
        try:
            import torchaudio

            # torchaudio expects (channels, samples)
            wav = waveform.detach().cpu().unsqueeze(0)
            torchaudio.save(str(resolved), wav, sample_rate)
        except ImportError as exc:
            raise ImportError(
                f"torchaudio is required to save {suffix} files. "
                "Install it with: pip install torchaudio"
            ) from exc
    else:
        supported = ", ".join(sorted(AUDIO_EXTENSIONS))
        raise UnsupportedFormatError(
            f"Unsupported audio extension '{suffix}'. Supported: {supported}"
        )


def _resample(waveform, orig_sr: int, target_sr: int):
    """Resample using torchaudio if available, else simple linear interpolation."""
    import torch

    try:
        import torchaudio

        return torchaudio.functional.resample(waveform, orig_sr, target_sr)
    except ImportError:
        # Fallback: simple linear interpolation (lower quality but functional)
        ratio = target_sr / orig_sr
        new_len = int(len(waveform) * ratio)
        indices = torch.linspace(0, len(waveform) - 1, new_len)
        idx_floor = indices.long().clamp(0, len(waveform) - 1)
        idx_ceil = (idx_floor + 1).clamp(0, len(waveform) - 1)
        frac = indices - idx_floor.float()
        return waveform[idx_floor] * (1 - frac) + waveform[idx_ceil] * frac


# ---------------------------------------------------------------------------
# Text I/O
# ---------------------------------------------------------------------------

def load_text(path: Path) -> str:
    """Read a text file with UTF-8 encoding."""
    resolved = _validate_path(path)
    return resolved.read_text(encoding="utf-8")


def save_text(content: str, path: Path) -> None:
    """Write *content* to *path* with UTF-8 encoding."""
    resolved = _validate_path(path)
    resolved.write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------
# Tabular I/O
# ---------------------------------------------------------------------------

def load_tabular(path: Path) -> pd.DataFrame:
    """Load tabular data from CSV, TSV, Parquet, or JSON.

    The format is detected from the file extension.
    """
    resolved = _validate_path(path)
    suffix = resolved.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(resolved)
    elif suffix == ".tsv":
        return pd.read_csv(resolved, sep="\t")
    elif suffix == ".parquet":
        return pd.read_parquet(resolved)
    elif suffix == ".json":
        return pd.read_json(resolved)
    else:
        supported = ", ".join(sorted(TABULAR_EXTENSIONS))
        raise UnsupportedFormatError(
            f"Unsupported tabular extension '{suffix}'. Supported: {supported}"
        )


def save_tabular(df: pd.DataFrame, path: Path) -> None:
    """Save *df* in the format indicated by *path*'s extension."""
    resolved = _validate_path(path)
    suffix = resolved.suffix.lower()

    if suffix == ".csv":
        df.to_csv(resolved, index=False)
    elif suffix == ".tsv":
        df.to_csv(resolved, sep="\t", index=False)
    elif suffix == ".parquet":
        df.to_parquet(resolved, index=False)
    elif suffix == ".json":
        df.to_json(resolved, orient="records")
    else:
        supported = ", ".join(sorted(TABULAR_EXTENSIONS))
        raise UnsupportedFormatError(
            f"Unsupported tabular extension '{suffix}'. Supported: {supported}"
        )


# ---------------------------------------------------------------------------
# Atomic write helper
# ---------------------------------------------------------------------------

def atomic_write(content_fn: Callable[[Path], None], path: Path) -> None:
    """Write via *content_fn* to a temp file, then atomically rename to *path*.

    This ensures that ``--inplace`` overwrites are crash-safe: the original
    file is only replaced once the new content has been fully flushed to disk.

    Parameters:
        content_fn: A callable that receives a temporary ``Path`` and writes
            the desired content to it.
        path: The final destination path.
    """
    resolved = _validate_path(path)
    parent = resolved.parent
    parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_path_str = tempfile.mkstemp(
        dir=str(parent), suffix=resolved.suffix
    )
    tmp_path = Path(tmp_path_str)
    try:
        os.close(fd)
        content_fn(tmp_path)
        # Atomic rename (same filesystem guaranteed by mkstemp in same dir)
        tmp_path.replace(resolved)
    except BaseException:
        # Clean up temp file on any failure
        tmp_path.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Image I/O
# ---------------------------------------------------------------------------


def load_image(path: Path):
    """Load an image file as a float32 tensor of shape (C, H, W) in [0, 1].

    Uses Pillow for loading and converts to RGB.

    Returns:
        torch.Tensor: float32 tensor of shape (3, H, W) with values in [0, 1].
    """
    import numpy as np
    import torch
    from PIL import Image

    resolved = _validate_path(path)
    suffix = resolved.suffix.lower()

    if suffix not in IMAGE_EXTENSIONS:
        supported = ", ".join(sorted(IMAGE_EXTENSIONS))
        raise UnsupportedFormatError(
            f"Unsupported image extension '{suffix}'. Supported: {supported}"
        )

    img = Image.open(str(resolved)).convert("RGB")
    arr = np.array(img, dtype=np.float32) / 255.0  # (H, W, C)
    tensor = torch.from_numpy(arr).permute(2, 0, 1)  # (C, H, W)
    return tensor


def save_image(tensor, path: Path) -> None:
    """Save a (C, H, W) float32 tensor in [0, 1] to an image file.

    Uses Pillow for saving. Format is determined by file extension.
    """
    import numpy as np
    from PIL import Image

    resolved = _validate_path(path)
    suffix = resolved.suffix.lower()

    if suffix not in IMAGE_EXTENSIONS:
        supported = ", ".join(sorted(IMAGE_EXTENSIONS))
        raise UnsupportedFormatError(
            f"Unsupported image extension '{suffix}'. Supported: {supported}"
        )

    # (C, H, W) -> (H, W, C), clamp to [0, 1], convert to uint8
    arr = tensor.detach().cpu().permute(1, 2, 0).numpy()
    arr = np.clip(arr, 0.0, 1.0)
    arr = (arr * 255.0).round().astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    img.save(str(resolved))


# ---------------------------------------------------------------------------
# Video I/O
# ---------------------------------------------------------------------------


def extract_video_frames(path: Path):
    """Extract all frames from a video file using OpenCV.

    Returns:
        tuple[list[torch.Tensor], float]: List of (C, H, W) float32 tensors
            in [0, 1] and the video fps.
    """
    import numpy as np
    import torch

    from cloak.exceptions import CloakError, ModelNotAvailableError

    resolved = _validate_path(path)

    try:
        import cv2
    except ImportError as exc:
        raise ModelNotAvailableError(
            "OpenCV is not installed. Install with: pip install opencv-python"
        ) from exc

    cap = cv2.VideoCapture(str(resolved))
    if not cap.isOpened():
        raise CloakError(f"Cannot open video file: {resolved}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0  # fallback

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # OpenCV reads BGR, convert to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        arr = frame_rgb.astype(np.float32) / 255.0  # (H, W, C)
        tensor = torch.from_numpy(arr).permute(2, 0, 1)  # (C, H, W)
        frames.append(tensor)

    cap.release()

    if not frames:
        raise CloakError("No frames could be extracted from video")

    return frames, fps


def extract_audio_track(path: Path):
    """Extract audio track from a video file to a temporary WAV file using FFmpeg.

    Returns:
        Path | None: Path to temporary WAV file, or None if no audio track.
    """
    import subprocess

    from cloak.exceptions import ModelNotAvailableError

    resolved = _validate_path(path)

    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise ModelNotAvailableError(
            "imageio-ffmpeg is not installed. Install with: pip install imageio-ffmpeg"
        ) from exc

    # Create temp file for audio
    fd, tmp_path_str = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    tmp_path = Path(tmp_path_str)

    try:
        result = subprocess.run(
            [
                ffmpeg_exe, "-i", str(resolved),
                "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
                "-y", str(tmp_path),
            ],
            capture_output=True,
            timeout=120,
        )
        # Check if audio was actually extracted (file should have content)
        if tmp_path.stat().st_size < 100:
            tmp_path.unlink(missing_ok=True)
            return None
        return tmp_path
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        tmp_path.unlink(missing_ok=True)
        return None


def reassemble_video(
    frames,
    audio_path,
    fps: float,
    output_path: Path,
) -> None:
    """Reassemble cloaked frames and optional audio into an output video.

    Uses OpenCV for writing frames and FFmpeg for muxing audio.

    Args:
        frames: List of (C, H, W) float32 tensors in [0, 1].
        audio_path: Path to audio WAV file, or None.
        fps: Frames per second for the output video.
        output_path: Path for the output video file.
    """
    import subprocess

    import numpy as np

    from cloak.exceptions import ModelNotAvailableError

    try:
        import cv2
    except ImportError as exc:
        raise ModelNotAvailableError(
            "OpenCV is not installed. Install with: pip install opencv-python"
        ) from exc

    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise ModelNotAvailableError(
            "imageio-ffmpeg is not installed. Install with: pip install imageio-ffmpeg"
        ) from exc

    resolved = _validate_path(output_path)

    if audio_path is not None:
        # Write frames to a temp video, then mux with audio
        fd, tmp_video_str = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        tmp_video = Path(tmp_video_str)
    else:
        tmp_video = resolved

    # Write frames with OpenCV
    first_frame = frames[0]
    _, h, w = first_frame.shape
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp_video), fourcc, fps, (w, h))

    for frame_tensor in frames:
        arr = frame_tensor.detach().cpu().permute(1, 2, 0).numpy()
        arr = np.clip(arr, 0.0, 1.0)
        arr = (arr * 255.0).round().astype(np.uint8)
        # Convert RGB to BGR for OpenCV
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        writer.write(bgr)

    writer.release()

    if audio_path is not None:
        # Mux video + audio with FFmpeg
        try:
            subprocess.run(
                [
                    ffmpeg_exe,
                    "-i", str(tmp_video),
                    "-i", str(audio_path),
                    "-c:v", "copy", "-c:a", "aac",
                    "-y", str(resolved),
                ],
                capture_output=True,
                check=True,
                timeout=120,
            )
        finally:
            Path(tmp_video).unlink(missing_ok=True)
