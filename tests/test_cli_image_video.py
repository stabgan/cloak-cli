"""Integration tests for CLI --type image and --type video.

Tests argument parsing and routing via typer.testing.CliRunner with mocked
engines to avoid model downloads.

Requirements: II.8 (CLI Extensions for Image/Video)
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from PIL import Image
from typer.testing import CliRunner

from cloak.cli import app
from cloak.models import ImageMetrics, VideoMetrics

runner = CliRunner()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _create_test_png(path: Path, width: int = 32, height: int = 32) -> Path:
    """Create a small valid PNG file using Pillow."""
    arr = np.random.default_rng(42).integers(0, 255, (height, width, 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    img.save(str(path))
    return path


def _create_test_mp4(path: Path) -> Path:
    """Create a dummy .mp4 file (content doesn't matter — engine is mocked)."""
    path.write_bytes(b"\x00" * 128)
    return path


def _dummy_image_metrics() -> ImageMetrics:
    return ImageMetrics(
        clip_cosine_similarity=0.75,
        lpips=0.04,
        ssim=0.96,
        perturbation_l_inf=0.01,
    )


def _dummy_video_metrics() -> VideoMetrics:
    return VideoMetrics(
        total_frames=5,
        processed_frames=5,
        mean_clip_cosine_similarity=0.72,
        mean_lpips=0.05,
        mean_ssim=0.95,
        min_ssim=0.92,
        max_lpips=0.07,
        audio_metrics=None,
        elapsed_seconds=1.0,
    )


# ---------------------------------------------------------------------------
# Image CLI tests
# ---------------------------------------------------------------------------


class TestCLIImageType:
    """Test that --type image is accepted and routes to ImageEngine."""

    @patch("cloak.io.save_image")
    @patch("cloak.io.load_image")
    @patch("cloak.image.engine.ImageEngine")
    def test_image_type_accepted(
        self, mock_engine_cls, mock_load, mock_save, tmp_path: Path
    ) -> None:
        """--type image should be accepted and invoke ImageEngine.cloak()."""
        png = _create_test_png(tmp_path / "photo.png")
        fake_tensor = torch.rand(3, 32, 32)
        mock_load.return_value = fake_tensor
        mock_engine = MagicMock()
        mock_engine.cloak.return_value = (fake_tensor, _dummy_image_metrics())
        mock_engine_cls.return_value = mock_engine

        result = runner.invoke(app, [str(png), "--type", "image"])

        assert result.exit_code == 0, result.output
        mock_engine.cloak.assert_called_once()

    @patch("cloak.io.save_image")
    @patch("cloak.io.load_image")
    @patch("cloak.image.engine.ImageEngine")
    def test_image_output_single_file(
        self, mock_engine_cls, mock_load, mock_save, tmp_path: Path
    ) -> None:
        """--output with a single image file should work."""
        png = _create_test_png(tmp_path / "photo.png")
        out = tmp_path / "out.png"
        fake_tensor = torch.rand(3, 32, 32)
        mock_load.return_value = fake_tensor
        mock_engine = MagicMock()
        mock_engine.cloak.return_value = (fake_tensor, _dummy_image_metrics())
        mock_engine_cls.return_value = mock_engine

        result = runner.invoke(app, [str(png), "--type", "image", "--output", str(out)])

        assert result.exit_code == 0, result.output
        mock_save.assert_called_once()
        # The output path passed to save_image should be the --output value
        saved_path = mock_save.call_args[0][1]
        assert Path(saved_path) == out

    def test_image_output_multiple_files_rejected(self, tmp_path: Path) -> None:
        """--output with multiple image files should be rejected."""
        _create_test_png(tmp_path / "a.png")
        _create_test_png(tmp_path / "b.png")

        result = runner.invoke(
            app, [str(tmp_path), "--type", "image", "--output", str(tmp_path / "out.png")]
        )

        assert result.exit_code == 1
        assert "cannot be used with multiple files" in result.output.lower()


# ---------------------------------------------------------------------------
# Video CLI tests
# ---------------------------------------------------------------------------


class TestCLIVideoType:
    """Test that --type video is accepted and routes to VideoEngine."""

    @patch("cloak.video.engine.VideoEngine")
    def test_video_type_accepted(self, mock_engine_cls, tmp_path: Path) -> None:
        """--type video should be accepted and invoke VideoEngine.cloak()."""
        mp4 = _create_test_mp4(tmp_path / "clip.mp4")
        out_path = tmp_path / "clip_cloaked.mp4"
        out_path.write_bytes(b"\x00" * 64)  # engine "writes" this

        mock_engine = MagicMock()
        mock_engine.cloak.return_value = (out_path, _dummy_video_metrics())
        mock_engine_cls.return_value = mock_engine

        result = runner.invoke(app, [str(mp4), "--type", "video"])

        assert result.exit_code == 0, result.output
        mock_engine.cloak.assert_called_once()

    @patch("cloak.video.engine.VideoEngine")
    def test_video_output_single_file(self, mock_engine_cls, tmp_path: Path) -> None:
        """--output with a single video file should work."""
        mp4 = _create_test_mp4(tmp_path / "clip.mp4")
        out = tmp_path / "result.mp4"
        # VideoEngine.cloak returns a path; the CLI moves it to --output
        engine_out = tmp_path / "clip_cloaked.mp4"
        engine_out.write_bytes(b"\x00" * 64)

        mock_engine = MagicMock()
        mock_engine.cloak.return_value = (engine_out, _dummy_video_metrics())
        mock_engine_cls.return_value = mock_engine

        result = runner.invoke(app, [str(mp4), "--type", "video", "--output", str(out)])

        assert result.exit_code == 0, result.output
        # The engine output should have been moved to --output path
        assert out.exists()

    def test_video_output_multiple_files_rejected(self, tmp_path: Path) -> None:
        """--output with multiple video files should be rejected."""
        _create_test_mp4(tmp_path / "a.mp4")
        _create_test_mp4(tmp_path / "b.mp4")

        result = runner.invoke(
            app, [str(tmp_path), "--type", "video", "--output", str(tmp_path / "out.mp4")]
        )

        assert result.exit_code == 1
        assert "cannot be used with multiple files" in result.output.lower()
