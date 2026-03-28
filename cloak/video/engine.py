"""Video cloaking engine — per-frame image cloaking with temporal consistency.

Orchestrates the full video cloaking pipeline: frame extraction via OpenCV,
per-frame PGD adversarial perturbation against CLIP with warm-start temporal
consistency, audio track cloaking via the existing AudioEngine, and video
reassembly via FFmpeg.
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from cloak.audio.engine import AudioEngine
from cloak.exceptions import CloakError
from cloak.image.engine import ImageEngine
from cloak.io import (
    extract_audio_track,
    extract_video_frames,
    load_audio,
    reassemble_video,
    save_audio,
)
from cloak.models import (
    AudioMetrics,
    ImageMetrics,
    VideoConfig,
    VideoMetrics,
)

if TYPE_CHECKING:
    pass


class VideoEngine:
    """Frame-level image cloaking + audio track cloaking with temporal consistency.

    Decomposes a video into frames and an optional audio track, applies
    per-frame ImageEngine cloaking with warm-start PGD (previous frame's
    converged delta as initialization), optionally cloaks the audio track
    via the existing AudioEngine, and reassembles the output.

    Parameters
    ----------
    config:
        Video cloaking configuration containing image_config, audio_config,
        temporal_warmstart, max_frames, and frame_skip settings.
    """

    def __init__(self, config: VideoConfig) -> None:
        self.config = config
        self._image_engine = ImageEngine(config.image_config)
        self._audio_engine: AudioEngine | None = None
        if config.audio_config is not None:
            self._audio_engine = AudioEngine(config.audio_config)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def cloak(self, video_path: Path) -> tuple[Path, VideoMetrics]:
        """Apply adversarial cloaking to a video file.

        Full pipeline:
        1. Extract frames (OpenCV) and audio track (FFmpeg)
        2. Cloak frames with warm-start PGD temporal consistency
        3. Cloak or pass-through audio track
        4. Reassemble cloaked frames + audio into output video

        The output file is written to the same directory as the input with
        a ``_cloaked`` suffix before the extension (e.g. ``clip_cloaked.mp4``).

        Parameters
        ----------
        video_path:
            Path to the input video file.

        Returns
        -------
        tuple[Path, VideoMetrics]
            The output video path and aggregated quality metrics.

        Raises
        ------
        CloakError
            If zero frames are extracted from the video.
        """
        start_time = time.monotonic()
        video_path = Path(video_path)

        # Build output path: same dir, _cloaked suffix before extension
        stem = video_path.stem
        suffix = video_path.suffix
        output_path = video_path.parent / f"{stem}_cloaked{suffix}"

        # Temp files to clean up
        temp_audio_path: Path | None = None
        cloaked_audio_path: Path | None = None

        try:
            # Step 1: Extract frames
            frames, fps = extract_video_frames(video_path)
            if not frames:
                raise CloakError("No frames could be extracted from video")
            total_frames = len(frames)

            # Apply frame_skip: keep every Nth frame
            if self.config.frame_skip > 1:
                frames = frames[:: self.config.frame_skip]

            # Apply max_frames cap
            if self.config.max_frames is not None:
                frames = frames[: self.config.max_frames]

            # Step 2: Extract audio track
            audio_path: Path | None = None
            try:
                audio_path = extract_audio_track(video_path)
            except Exception:
                warnings.warn(
                    "Audio extraction failed. Proceeding with frame-only cloaking.",
                    stacklevel=2,
                )
                audio_path = None

            if audio_path is not None:
                temp_audio_path = audio_path

            # Step 3: Cloak frames
            cloaked_frames, frame_metrics = self._cloak_frames(frames)

            # Step 4: Handle audio
            audio_metrics: AudioMetrics | None = None
            final_audio_path: Path | None = None

            if audio_path is not None:
                if self._audio_engine is not None:
                    # Cloak audio with AudioEngine
                    try:
                        waveform = load_audio(
                            audio_path,
                            sample_rate=self.config.audio_config.sample_rate,
                        )
                        cloaked_waveform, audio_metrics = self._audio_engine.cloak(
                            waveform,
                        )
                        # Save cloaked audio to temp file
                        cloaked_audio_path = audio_path.parent / (
                            audio_path.stem + "_cloaked" + audio_path.suffix
                        )
                        save_audio(
                            cloaked_waveform,
                            cloaked_audio_path,
                            sample_rate=self.config.audio_config.sample_rate,
                        )
                        final_audio_path = cloaked_audio_path
                    except Exception:
                        warnings.warn(
                            "Audio cloaking failed. Using original audio track.",
                            stacklevel=2,
                        )
                        final_audio_path = audio_path
                else:
                    # audio_config is None: pass original audio through
                    final_audio_path = audio_path

            # Step 5: Reassemble video
            reassemble_video(cloaked_frames, final_audio_path, fps, output_path)

            # Step 6: Aggregate metrics
            elapsed = time.monotonic() - start_time
            metrics = self._aggregate_metrics(
                frame_metrics, audio_metrics, total_frames, len(cloaked_frames), elapsed,
            )

            return output_path, metrics

        finally:
            # Clean up temporary files
            if temp_audio_path is not None:
                temp_audio_path.unlink(missing_ok=True)
            if cloaked_audio_path is not None:
                cloaked_audio_path.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # Frame cloaking with temporal consistency
    # ------------------------------------------------------------------

    def _cloak_frames(
        self,
        frames: list[torch.Tensor],
    ) -> tuple[list[torch.Tensor], list[ImageMetrics]]:
        """Cloak all frames with warm-start temporal consistency.

        When ``temporal_warmstart`` is enabled, each frame's PGD is
        initialized with the previous frame's converged delta. If the
        frame shape changes (e.g. resolution switch), the delta is
        discarded and default initialization is used.

        Parameters
        ----------
        frames:
            Non-empty list of float32 tensors of shape ``(C, H, W)``
            with values in [0, 1].

        Returns
        -------
        tuple[list[torch.Tensor], list[ImageMetrics]]
            Cloaked frames and per-frame quality metrics.
        """
        cloaked_frames: list[torch.Tensor] = []
        frame_metrics: list[ImageMetrics] = []
        prev_delta: torch.Tensor | None = None

        for frame in frames:
            init_delta: torch.Tensor | None = None

            if self.config.temporal_warmstart and prev_delta is not None:
                # Discard init_delta if frame shape changed
                if prev_delta.shape == frame.shape:
                    init_delta = prev_delta
                else:
                    init_delta = None

            cloaked, metrics = self._image_engine.cloak(frame, init_delta=init_delta)
            cloaked_frames.append(cloaked)
            frame_metrics.append(metrics)

            # Compute converged delta for warm-start of next frame
            prev_delta = (cloaked.to(frame.device) - frame).detach()

        return cloaked_frames, frame_metrics

    # ------------------------------------------------------------------
    # Metrics aggregation
    # ------------------------------------------------------------------

    def _aggregate_metrics(
        self,
        frame_metrics: list[ImageMetrics],
        audio_metrics: AudioMetrics | None,
        total_frames: int | None = None,
        processed_frames: int | None = None,
        elapsed_seconds: float = 0.0,
    ) -> VideoMetrics:
        """Aggregate per-frame metrics into video-level summary.

        Computes mean values for clip_cosine_similarity, lpips, and ssim
        across all processed frames, and tracks worst-case min_ssim and
        max_lpips.

        Parameters
        ----------
        frame_metrics:
            Per-frame ImageMetrics from ``_cloak_frames``.
        audio_metrics:
            AudioMetrics from audio cloaking, or None if no audio.
        total_frames:
            Total number of frames in the original video.
        processed_frames:
            Number of frames actually processed (after skip/cap).
        elapsed_seconds:
            Wall-clock time for the full pipeline.

        Returns
        -------
        VideoMetrics
            Aggregated video quality metrics.
        """
        n = len(frame_metrics)
        if total_frames is None:
            total_frames = n
        if processed_frames is None:
            processed_frames = n

        clip_sims = [m.clip_cosine_similarity for m in frame_metrics]
        lpips_vals = [m.lpips for m in frame_metrics]
        ssim_vals = [m.ssim for m in frame_metrics]

        return VideoMetrics(
            total_frames=total_frames,
            processed_frames=processed_frames,
            mean_clip_cosine_similarity=sum(clip_sims) / n,
            mean_lpips=sum(lpips_vals) / n,
            mean_ssim=sum(ssim_vals) / n,
            min_ssim=min(ssim_vals),
            max_lpips=max(lpips_vals),
            audio_metrics=audio_metrics,
            elapsed_seconds=elapsed_seconds,
        )
