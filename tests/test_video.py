"""Unit tests for VideoEngine._aggregate_metrics().

Tests the pure-computation aggregation of per-frame ImageMetrics into
video-level VideoMetrics, covering mean computation, worst-case tracking,
and optional audio metrics.

Requirements: 10.3, 10.4
"""

from __future__ import annotations

import math

import pytest

from cloak.models import (
    AudioMetrics,
    ImageConfig,
    ImageMetrics,
    VideoConfig,
    VideoMetrics,
)
from cloak.video.engine import VideoEngine


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_video_engine() -> VideoEngine:
    """Create a VideoEngine with a minimal config (no model downloads)."""
    config = VideoConfig(
        image_config=ImageConfig(
            epsilon=0.01,
            pgd_iterations=2,
            pgd_alpha=0.002,
            clip_model="ViT-B-32",
            clip_pretrained="openai",
            max_lpips=0.08,
            min_ssim=0.95,
            lpips_lambda=10.0,
            resize_max=1024,
        ),
        audio_config=None,
        temporal_warmstart=True,
        max_frames=None,
        frame_skip=1,
    )
    return VideoEngine(config)


def _m(clip: float, lpips: float, ssim: float, linf: float = 0.01) -> ImageMetrics:
    """Shorthand for creating an ImageMetrics instance."""
    return ImageMetrics(
        clip_cosine_similarity=clip,
        lpips=lpips,
        ssim=ssim,
        perturbation_l_inf=linf,
    )


# ---------------------------------------------------------------------------
# Tests — mean computation (Requirement 10.3)
# ---------------------------------------------------------------------------

class TestAggregateMeanComputation:
    """Verify mean_clip_cosine_similarity, mean_lpips, mean_ssim."""

    def test_single_frame(self) -> None:
        engine = _make_video_engine()
        metrics = [_m(clip=0.8, lpips=0.04, ssim=0.96)]
        result = engine._aggregate_metrics(metrics, audio_metrics=None)

        assert result.mean_clip_cosine_similarity == pytest.approx(0.8)
        assert result.mean_lpips == pytest.approx(0.04)
        assert result.mean_ssim == pytest.approx(0.96)

    def test_multiple_frames(self) -> None:
        engine = _make_video_engine()
        metrics = [
            _m(clip=0.6, lpips=0.02, ssim=0.98),
            _m(clip=0.8, lpips=0.06, ssim=0.94),
            _m(clip=0.7, lpips=0.04, ssim=0.96),
        ]
        result = engine._aggregate_metrics(metrics, audio_metrics=None)

        assert result.mean_clip_cosine_similarity == pytest.approx(0.7)
        assert result.mean_lpips == pytest.approx(0.04)
        assert result.mean_ssim == pytest.approx(0.96)

    def test_identical_frames(self) -> None:
        engine = _make_video_engine()
        metrics = [_m(clip=0.5, lpips=0.03, ssim=0.97)] * 5
        result = engine._aggregate_metrics(metrics, audio_metrics=None)

        assert result.mean_clip_cosine_similarity == pytest.approx(0.5)
        assert result.mean_lpips == pytest.approx(0.03)
        assert result.mean_ssim == pytest.approx(0.97)


# ---------------------------------------------------------------------------
# Tests — worst-case tracking (Requirement 10.4)
# ---------------------------------------------------------------------------

class TestAggregateWorstCase:
    """Verify min_ssim and max_lpips worst-case indicators."""

    def test_min_ssim_tracked(self) -> None:
        engine = _make_video_engine()
        metrics = [
            _m(clip=0.7, lpips=0.03, ssim=0.98),
            _m(clip=0.7, lpips=0.03, ssim=0.91),
            _m(clip=0.7, lpips=0.03, ssim=0.95),
        ]
        result = engine._aggregate_metrics(metrics, audio_metrics=None)
        assert result.min_ssim == pytest.approx(0.91)

    def test_max_lpips_tracked(self) -> None:
        engine = _make_video_engine()
        metrics = [
            _m(clip=0.7, lpips=0.02, ssim=0.96),
            _m(clip=0.7, lpips=0.09, ssim=0.96),
            _m(clip=0.7, lpips=0.05, ssim=0.96),
        ]
        result = engine._aggregate_metrics(metrics, audio_metrics=None)
        assert result.max_lpips == pytest.approx(0.09)

    def test_single_frame_worst_case(self) -> None:
        engine = _make_video_engine()
        metrics = [_m(clip=0.7, lpips=0.04, ssim=0.95)]
        result = engine._aggregate_metrics(metrics, audio_metrics=None)
        assert result.min_ssim == pytest.approx(0.95)
        assert result.max_lpips == pytest.approx(0.04)


# ---------------------------------------------------------------------------
# Tests — with and without audio_metrics
# ---------------------------------------------------------------------------

class TestAggregateAudioMetrics:
    """Verify audio_metrics passthrough."""

    def test_no_audio_metrics(self) -> None:
        engine = _make_video_engine()
        metrics = [_m(clip=0.7, lpips=0.04, ssim=0.96)]
        result = engine._aggregate_metrics(metrics, audio_metrics=None)
        assert result.audio_metrics is None

    def test_with_audio_metrics(self) -> None:
        engine = _make_video_engine()
        audio = AudioMetrics(
            pesq=3.8,
            snr_db=38.0,
            perturbation_l_inf=0.003,
            estimated_wer_increase=0.15,
        )
        metrics = [_m(clip=0.7, lpips=0.04, ssim=0.96)]
        result = engine._aggregate_metrics(metrics, audio_metrics=audio)

        assert result.audio_metrics is not None
        assert result.audio_metrics.pesq == pytest.approx(3.8)
        assert result.audio_metrics.snr_db == pytest.approx(38.0)


# ---------------------------------------------------------------------------
# Tests — total_frames and processed_frames
# ---------------------------------------------------------------------------

class TestAggregateFrameCounts:
    """Verify total_frames and processed_frames passthrough."""

    def test_defaults_to_metric_count(self) -> None:
        engine = _make_video_engine()
        metrics = [_m(clip=0.7, lpips=0.04, ssim=0.96)] * 3
        result = engine._aggregate_metrics(metrics, audio_metrics=None)
        assert result.total_frames == 3
        assert result.processed_frames == 3

    def test_explicit_frame_counts(self) -> None:
        engine = _make_video_engine()
        metrics = [_m(clip=0.7, lpips=0.04, ssim=0.96)] * 3
        result = engine._aggregate_metrics(
            metrics, audio_metrics=None, total_frames=100, processed_frames=3,
        )
        assert result.total_frames == 100
        assert result.processed_frames == 3

    def test_elapsed_seconds(self) -> None:
        engine = _make_video_engine()
        metrics = [_m(clip=0.7, lpips=0.04, ssim=0.96)]
        result = engine._aggregate_metrics(
            metrics, audio_metrics=None, elapsed_seconds=12.5,
        )
        assert result.elapsed_seconds == pytest.approx(12.5)
