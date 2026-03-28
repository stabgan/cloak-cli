"""Unit tests for cloak.io — file discovery, text/tabular I/O, image/video I/O, and atomic write."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from cloak.exceptions import UnsupportedFormatError
from cloak.io import (
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    _MODALITY_EXTENSIONS,
    atomic_write,
    discover_files,
    load_image,
    load_tabular,
    load_text,
    save_image,
    save_tabular,
    save_text,
)


# ---------------------------------------------------------------------------
# discover_files
# ---------------------------------------------------------------------------


class TestDiscoverFilesSingleFile:
    """discover_files with a single file path."""

    def test_returns_single_text_file(self, tmp_path: Path):
        f = tmp_path / "readme.md"
        f.write_text("hello")
        result = discover_files(f, "text")
        assert result == [f.resolve()]

    def test_returns_single_csv_file(self, tmp_path: Path):
        f = tmp_path / "data.csv"
        f.write_text("a,b\n1,2")
        result = discover_files(f, "tabular")
        assert result == [f.resolve()]

    def test_returns_single_audio_file(self, tmp_path: Path):
        f = tmp_path / "song.wav"
        f.write_bytes(b"\x00")
        result = discover_files(f, "audio")
        assert result == [f.resolve()]


class TestDiscoverFilesDirectory:
    """discover_files with a directory containing multiple files."""

    def test_finds_all_text_files(self, tmp_path: Path):
        (tmp_path / "a.md").write_text("a")
        (tmp_path / "b.txt").write_text("b")
        (tmp_path / "c.py").write_text("c")  # should be ignored
        result = discover_files(tmp_path, "text")
        names = {p.name for p in result}
        assert names == {"a.md", "b.txt"}

    def test_finds_all_tabular_files(self, tmp_path: Path):
        (tmp_path / "data.csv").write_text("a\n1")
        (tmp_path / "data.tsv").write_text("a\n1")
        (tmp_path / "other.txt").write_text("x")
        result = discover_files(tmp_path, "tabular")
        names = {p.name for p in result}
        assert names == {"data.csv", "data.tsv"}

    def test_empty_directory_returns_empty(self, tmp_path: Path):
        result = discover_files(tmp_path, "audio")
        assert result == []


class TestDiscoverFilesUnsupported:
    """discover_files raises UnsupportedFormatError for wrong extension."""

    def test_wrong_extension_for_text(self, tmp_path: Path):
        f = tmp_path / "data.csv"
        f.write_text("a,b")
        with pytest.raises(UnsupportedFormatError, match="Unsupported extension"):
            discover_files(f, "text")

    def test_wrong_extension_for_audio(self, tmp_path: Path):
        f = tmp_path / "readme.md"
        f.write_text("hello")
        with pytest.raises(UnsupportedFormatError, match="Supported formats"):
            discover_files(f, "audio")


class TestDiscoverFilesPathTraversal:
    """discover_files rejects paths with '..' traversal."""

    def test_dotdot_in_path_raises(self, tmp_path: Path):
        evil = tmp_path / "sub" / ".." / "escape.txt"
        with pytest.raises(ValueError, match="Path traversal"):
            discover_files(evil, "text")


# ---------------------------------------------------------------------------
# Text I/O round-trip
# ---------------------------------------------------------------------------


class TestTextIO:
    def test_round_trip(self, tmp_path: Path):
        content = "Hello, world!\nLine two with émojis 🎉"
        f = tmp_path / "test.txt"
        save_text(content, f)
        assert load_text(f) == content

    def test_utf8_encoding(self, tmp_path: Path):
        content = "日本語テスト — Ñoño"
        f = tmp_path / "unicode.md"
        save_text(content, f)
        assert load_text(f) == content


# ---------------------------------------------------------------------------
# Tabular I/O round-trip
# ---------------------------------------------------------------------------


class TestTabularCSV:
    def test_csv_round_trip(self, tmp_path: Path):
        df = pd.DataFrame({"name": ["Alice", "Bob"], "age": [30, 25]})
        f = tmp_path / "data.csv"
        save_tabular(df, f)
        loaded = load_tabular(f)
        pd.testing.assert_frame_equal(loaded, df)

    def test_tsv_round_trip(self, tmp_path: Path):
        df = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
        f = tmp_path / "data.tsv"
        save_tabular(df, f)
        loaded = load_tabular(f)
        pd.testing.assert_frame_equal(loaded, df)


class TestTabularParquet:
    def test_parquet_round_trip(self, tmp_path: Path):
        pytest.importorskip("pyarrow")
        df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        f = tmp_path / "data.parquet"
        save_tabular(df, f)
        loaded = load_tabular(f)
        pd.testing.assert_frame_equal(loaded, df)


class TestTabularJSON:
    def test_json_round_trip(self, tmp_path: Path):
        df = pd.DataFrame({"col": [10, 20], "label": ["a", "b"]})
        f = tmp_path / "data.json"
        save_tabular(df, f)
        loaded = load_tabular(f)
        pd.testing.assert_frame_equal(loaded, df)


# ---------------------------------------------------------------------------
# Atomic write
# ---------------------------------------------------------------------------


class TestAtomicWrite:
    def test_creates_file(self, tmp_path: Path):
        target = tmp_path / "output.txt"
        atomic_write(lambda p: p.write_text("atomic content"), target)
        assert target.read_text() == "atomic content"

    def test_overwrites_existing(self, tmp_path: Path):
        target = tmp_path / "output.txt"
        target.write_text("old")
        atomic_write(lambda p: p.write_text("new"), target)
        assert target.read_text() == "new"

    def test_no_partial_write_on_failure(self, tmp_path: Path):
        target = tmp_path / "output.txt"
        target.write_text("original")

        def failing_writer(p: Path):
            p.write_text("partial")
            raise RuntimeError("simulated crash")

        with pytest.raises(RuntimeError, match="simulated crash"):
            atomic_write(failing_writer, target)

        # Original file should be untouched
        assert target.read_text() == "original"


# ---------------------------------------------------------------------------
# Image / Video extension registration
# ---------------------------------------------------------------------------


class TestImageVideoExtensions:
    """IMAGE_EXTENSIONS and VIDEO_EXTENSIONS are registered in _MODALITY_EXTENSIONS."""

    def test_image_extensions_registered(self):
        assert "image" in _MODALITY_EXTENSIONS
        assert _MODALITY_EXTENSIONS["image"] is IMAGE_EXTENSIONS

    def test_video_extensions_registered(self):
        assert "video" in _MODALITY_EXTENSIONS
        assert _MODALITY_EXTENSIONS["video"] is VIDEO_EXTENSIONS

    def test_image_extensions_content(self):
        assert IMAGE_EXTENSIONS == {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}

    def test_video_extensions_content(self):
        assert VIDEO_EXTENSIONS == {".mp4", ".avi", ".mov", ".mkv", ".webm"}


# ---------------------------------------------------------------------------
# discover_files — image modality
# ---------------------------------------------------------------------------


class TestDiscoverFilesImage:
    """discover_files with image modality."""

    def test_returns_single_image_file(self, tmp_path: Path):
        f = tmp_path / "photo.png"
        f.write_bytes(b"\x00")
        result = discover_files(f, "image")
        assert result == [f.resolve()]

    def test_finds_all_image_files(self, tmp_path: Path):
        for ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"):
            (tmp_path / f"img{ext}").write_bytes(b"\x00")
        # non-image file should be ignored
        (tmp_path / "readme.txt").write_text("hi")
        result = discover_files(tmp_path, "image")
        names = {p.name for p in result}
        assert names == {"img.png", "img.jpg", "img.jpeg", "img.webp", "img.bmp", "img.tiff"}

    def test_wrong_extension_raises(self, tmp_path: Path):
        f = tmp_path / "data.csv"
        f.write_text("a,b")
        with pytest.raises(UnsupportedFormatError, match="Unsupported extension"):
            discover_files(f, "image")


# ---------------------------------------------------------------------------
# discover_files — video modality
# ---------------------------------------------------------------------------


class TestDiscoverFilesVideo:
    """discover_files with video modality."""

    def test_returns_single_video_file(self, tmp_path: Path):
        f = tmp_path / "clip.mp4"
        f.write_bytes(b"\x00")
        result = discover_files(f, "video")
        assert result == [f.resolve()]

    def test_finds_all_video_files(self, tmp_path: Path):
        for ext in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
            (tmp_path / f"vid{ext}").write_bytes(b"\x00")
        (tmp_path / "photo.png").write_bytes(b"\x00")
        result = discover_files(tmp_path, "video")
        names = {p.name for p in result}
        assert names == {"vid.mp4", "vid.avi", "vid.mov", "vid.mkv", "vid.webm"}

    def test_wrong_extension_raises(self, tmp_path: Path):
        f = tmp_path / "photo.png"
        f.write_bytes(b"\x00")
        with pytest.raises(UnsupportedFormatError, match="Unsupported extension"):
            discover_files(f, "video")


# ---------------------------------------------------------------------------
# UnsupportedFormatError for invalid extensions (image & video I/O)
# ---------------------------------------------------------------------------


class TestUnsupportedFormatImageVideo:
    """load_image / save_image raise UnsupportedFormatError for bad extensions."""

    def test_load_image_unsupported_ext(self, tmp_path: Path):
        f = tmp_path / "data.gif"
        f.write_bytes(b"\x00")
        with pytest.raises(UnsupportedFormatError, match="Unsupported image extension"):
            load_image(f)

    def test_save_image_unsupported_ext(self, tmp_path: Path):
        tensor = torch.zeros(3, 4, 4)
        f = tmp_path / "out.gif"
        with pytest.raises(UnsupportedFormatError, match="Unsupported image extension"):
            save_image(tensor, f)


# ---------------------------------------------------------------------------
# Image I/O — load_image / save_image
# ---------------------------------------------------------------------------


def _make_test_png(tmp_path: Path, h: int = 8, w: int = 12) -> Path:
    """Create a small test PNG image using Pillow and return its path."""
    from PIL import Image

    arr = np.random.default_rng(42).integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    p = tmp_path / "test.png"
    img.save(str(p))
    return p


class TestLoadImage:
    """load_image returns correct shape and dtype."""

    def test_shape_and_dtype(self, tmp_path: Path):
        p = _make_test_png(tmp_path, h=8, w=12)
        tensor = load_image(p)
        assert tensor.shape == (3, 8, 12)
        assert tensor.dtype == torch.float32

    def test_values_in_unit_range(self, tmp_path: Path):
        p = _make_test_png(tmp_path)
        tensor = load_image(p)
        assert tensor.min() >= 0.0
        assert tensor.max() <= 1.0


class TestSaveImage:
    """save_image writes file to disk."""

    def test_creates_file(self, tmp_path: Path):
        tensor = torch.rand(3, 6, 6)
        out = tmp_path / "output.png"
        save_image(tensor, out)
        assert out.exists()
        assert out.stat().st_size > 0

    def test_round_trip_lossless_png(self, tmp_path: Path):
        """PNG is lossless — a uint8-quantised tensor should survive a round trip."""
        arr = np.random.default_rng(99).integers(0, 256, size=(3, 10, 10), dtype=np.uint8)
        tensor = torch.from_numpy(arr.astype(np.float32) / 255.0)
        out = tmp_path / "rt.png"
        save_image(tensor, out)
        loaded = load_image(out)
        assert torch.equal(tensor, loaded)
