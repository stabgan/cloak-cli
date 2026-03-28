"""Property-based tests for image and video config validation, I/O, file discovery,
and CLIPEncoder preprocessing contracts."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import given, settings, assume
import hypothesis.strategies as st

from cloak.exceptions import UnsupportedFormatError
from cloak.image.clip_encoder import CLIPEncoder
from cloak.io import (
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    discover_files,
    load_image,
    save_image,
)
from cloak.models import (
    AudioConfig,
    ImageConfig,
    ImageMetrics,
    VideoConfig,
    AUDIO_STRENGTH_PROFILES,
    Strength,
)


# ---------------------------------------------------------------------------
# Helpers — valid defaults for building configs
# ---------------------------------------------------------------------------

_VALID_IMAGE_DEFAULTS = dict(
    epsilon=0.01,
    pgd_iterations=20,
    pgd_alpha=0.002,
    clip_model="ViT-B-32",
    clip_pretrained="openai",
    max_lpips=0.08,
    min_ssim=0.95,
    lpips_lambda=10.0,
    resize_max=1024,
)

_VALID_AUDIO = AUDIO_STRENGTH_PROFILES[Strength.medium]


def _make_image_config(**overrides) -> ImageConfig:
    kw = {**_VALID_IMAGE_DEFAULTS, **overrides}
    return ImageConfig(**kw)


def _make_video_config(frame_skip: int = 1, image_overrides: dict | None = None) -> VideoConfig:
    img = _make_image_config(**(image_overrides or {}))
    return VideoConfig(
        image_config=img,
        audio_config=_VALID_AUDIO,
        temporal_warmstart=True,
        max_frames=None,
        frame_skip=frame_skip,
    )


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

# Floats that are strictly outside [0.001, 0.1]
_invalid_epsilon = st.one_of(
    st.floats(max_value=0.001, exclude_max=True, allow_nan=False, allow_infinity=False),
    st.floats(min_value=0.1, exclude_min=True, allow_nan=False, allow_infinity=False,
              max_value=1e6),
)

# Integers < 1
_invalid_pgd_iterations = st.integers(max_value=0)

# Floats outside (0, 0.5]  — i.e. <= 0 or > 0.5
_invalid_max_lpips = st.one_of(
    st.floats(max_value=0.0, allow_nan=False, allow_infinity=False),
    st.floats(min_value=0.5, exclude_min=True, allow_nan=False, allow_infinity=False,
              max_value=1e6),
)

# Floats outside [0.5, 1.0]
_invalid_min_ssim = st.one_of(
    st.floats(max_value=0.5, exclude_max=True, allow_nan=False, allow_infinity=False),
    st.floats(min_value=1.0, exclude_min=True, allow_nan=False, allow_infinity=False,
              max_value=1e6),
)

# Valid ranges for generating configs that should pass
_valid_epsilon = st.floats(min_value=0.001, max_value=0.1, allow_nan=False, allow_infinity=False)
_valid_pgd_iterations = st.integers(min_value=1, max_value=1000)
_valid_max_lpips = st.floats(
    min_value=1e-9, max_value=0.5, allow_nan=False, allow_infinity=False,
).filter(lambda x: x > 0.0)
_valid_min_ssim = st.floats(min_value=0.5, max_value=1.0, allow_nan=False, allow_infinity=False)

# frame_skip < 1
_invalid_frame_skip = st.integers(max_value=0)
_valid_frame_skip = st.integers(min_value=1, max_value=1000)


# ---------------------------------------------------------------------------
# Property 13: Config validation rejects invalid parameters
# **Validates: Requirements 9.1, 9.2, 9.3, 9.4, 9.7**
# ---------------------------------------------------------------------------

@given(epsilon=_invalid_epsilon)
@settings(max_examples=100)
def test_invalid_epsilon_raises(epsilon: float) -> None:
    """ImageConfig.validate() rejects epsilon outside [0.001, 0.1]."""
    cfg = _make_image_config(epsilon=epsilon)
    with pytest.raises(ValueError, match="epsilon"):
        cfg.validate()


@given(iters=_invalid_pgd_iterations)
@settings(max_examples=100)
def test_invalid_pgd_iterations_raises(iters: int) -> None:
    """ImageConfig.validate() rejects pgd_iterations < 1."""
    cfg = _make_image_config(pgd_iterations=iters)
    with pytest.raises(ValueError, match="pgd_iterations"):
        cfg.validate()


@given(lpips=_invalid_max_lpips)
@settings(max_examples=100)
def test_invalid_max_lpips_raises(lpips: float) -> None:
    """ImageConfig.validate() rejects max_lpips outside (0, 0.5]."""
    cfg = _make_image_config(max_lpips=lpips)
    with pytest.raises(ValueError, match="max_lpips"):
        cfg.validate()


@given(ssim=_invalid_min_ssim)
@settings(max_examples=100)
def test_invalid_min_ssim_raises(ssim: float) -> None:
    """ImageConfig.validate() rejects min_ssim outside [0.5, 1.0]."""
    cfg = _make_image_config(min_ssim=ssim)
    with pytest.raises(ValueError, match="min_ssim"):
        cfg.validate()


@given(frame_skip=_invalid_frame_skip)
@settings(max_examples=100)
def test_invalid_frame_skip_raises(frame_skip: int) -> None:
    """VideoConfig.validate() rejects frame_skip < 1."""
    cfg = _make_video_config(frame_skip=frame_skip)
    with pytest.raises(ValueError, match="frame_skip"):
        cfg.validate()


@given(
    epsilon=_valid_epsilon,
    pgd_iterations=_valid_pgd_iterations,
    max_lpips=_valid_max_lpips,
    min_ssim=_valid_min_ssim,
    frame_skip=_valid_frame_skip,
)
@settings(max_examples=100)
def test_valid_configs_pass_validation(
    epsilon: float,
    pgd_iterations: int,
    max_lpips: float,
    min_ssim: float,
    frame_skip: int,
) -> None:
    """Configs with all parameters in valid ranges pass validation."""
    img_cfg = _make_image_config(
        epsilon=epsilon,
        pgd_iterations=pgd_iterations,
        max_lpips=max_lpips,
        min_ssim=min_ssim,
    )
    img_cfg.validate()  # should not raise

    vid_cfg = VideoConfig(
        image_config=img_cfg,
        audio_config=_VALID_AUDIO,
        temporal_warmstart=True,
        max_frames=None,
        frame_skip=frame_skip,
    )
    vid_cfg.validate()  # should not raise


# ---------------------------------------------------------------------------
# Strategies for image I/O and file discovery tests
# ---------------------------------------------------------------------------

# Lossless image formats for round-trip testing
_LOSSLESS_FORMATS = st.sampled_from([".png", ".bmp", ".tiff"])

# Small image dimensions to keep tests fast
_image_hw = st.integers(min_value=2, max_value=32)


@st.composite
def _uint8_image_tensor(draw):
    """Generate a random (3, H, W) float32 tensor with uint8-quantized values."""
    h = draw(_image_hw)
    w = draw(_image_hw)
    # Generate uint8 values, then convert to float32 / 255.0
    arr = draw(
        st.from_type(type).filter(lambda _: True)  # placeholder, replaced below
    ) if False else None
    # Use numpy RNG seeded from hypothesis for reproducibility
    seed = draw(st.integers(min_value=0, max_value=2**31))
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size=(3, h, w), dtype=np.uint8)
    return torch.from_numpy(raw.astype(np.float32) / 255.0)


# All supported extensions combined
_ALL_SUPPORTED = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS

# Strategy for unsupported extensions: random short strings that are NOT in the supported sets
_unsupported_ext = st.text(
    alphabet=st.sampled_from("abcdefghijklmnopqrstuvwxyz0123456789"),
    min_size=2,
    max_size=6,
).map(lambda s: f".{s}").filter(lambda ext: ext not in _ALL_SUPPORTED)


# ---------------------------------------------------------------------------
# Property 9: Image I/O round-trip (lossless)
# **Validates: Requirements 6.4**
# ---------------------------------------------------------------------------

@given(data=st.data())
@settings(max_examples=100)
def test_image_io_round_trip_lossless(data, tmp_path_factory) -> None:
    """For any uint8-quantized image tensor, saving to a lossless format and
    loading back shall produce an identical tensor."""
    h = data.draw(_image_hw, label="height")
    w = data.draw(_image_hw, label="width")
    seed = data.draw(st.integers(min_value=0, max_value=2**31), label="seed")
    fmt = data.draw(_LOSSLESS_FORMATS, label="format")

    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size=(3, h, w), dtype=np.uint8)
    tensor = torch.from_numpy(raw.astype(np.float32) / 255.0)

    tmp_dir = tmp_path_factory.mktemp("roundtrip")
    fpath = tmp_dir / f"test_img{fmt}"

    save_image(tensor, fpath)
    loaded = load_image(fpath)

    assert torch.equal(tensor, loaded), (
        f"Round-trip failed for format {fmt} with shape ({3}, {h}, {w}). "
        f"Max diff: {(tensor - loaded).abs().max().item():.6f}"
    )


# ---------------------------------------------------------------------------
# Property 12: File discovery recognizes supported extensions
# **Validates: Requirements 6.1, 7.1**
# ---------------------------------------------------------------------------

@given(ext=st.sampled_from(sorted(IMAGE_EXTENSIONS)))
@settings(max_examples=100)
def test_file_discovery_image_extensions(ext: str, tmp_path_factory) -> None:
    """For any extension in IMAGE_EXTENSIONS, discover_files shall include
    that file for the image modality."""
    tmp_dir = tmp_path_factory.mktemp("discover_img")
    fpath = tmp_dir / f"sample{ext}"
    fpath.write_bytes(b"\x00")

    result = discover_files(fpath, "image")
    assert len(result) == 1
    assert result[0] == fpath.resolve()


@given(ext=st.sampled_from(sorted(VIDEO_EXTENSIONS)))
@settings(max_examples=100)
def test_file_discovery_video_extensions(ext: str, tmp_path_factory) -> None:
    """For any extension in VIDEO_EXTENSIONS, discover_files shall include
    that file for the video modality."""
    tmp_dir = tmp_path_factory.mktemp("discover_vid")
    fpath = tmp_dir / f"sample{ext}"
    fpath.write_bytes(b"\x00")

    result = discover_files(fpath, "video")
    assert len(result) == 1
    assert result[0] == fpath.resolve()


# ---------------------------------------------------------------------------
# Property 11: Unsupported format rejection
# **Validates: Requirements 6.6, 7.4**
# ---------------------------------------------------------------------------

@given(ext=_unsupported_ext)
@settings(max_examples=100)
def test_unsupported_format_rejection_image(ext: str, tmp_path_factory) -> None:
    """For any file with an extension NOT in IMAGE_EXTENSIONS,
    discover_files shall raise UnsupportedFormatError for image modality."""
    tmp_dir = tmp_path_factory.mktemp("unsupported_img")
    fpath = tmp_dir / f"file{ext}"
    fpath.write_bytes(b"\x00")

    with pytest.raises(UnsupportedFormatError):
        discover_files(fpath, "image")


@given(ext=_unsupported_ext)
@settings(max_examples=100)
def test_unsupported_format_rejection_video(ext: str, tmp_path_factory) -> None:
    """For any file with an extension NOT in VIDEO_EXTENSIONS,
    discover_files shall raise UnsupportedFormatError for video modality."""
    tmp_dir = tmp_path_factory.mktemp("unsupported_vid")
    fpath = tmp_dir / f"file{ext}"
    fpath.write_bytes(b"\x00")

    with pytest.raises(UnsupportedFormatError):
        discover_files(fpath, "video")


# ---------------------------------------------------------------------------
# Strategies for CLIPEncoder property tests
# ---------------------------------------------------------------------------

# Batch size, channels (always 3 for CLIP), and spatial dims
_batch_size = st.integers(min_value=1, max_value=4)
_spatial_dim = st.integers(min_value=8, max_value=128)


# ---------------------------------------------------------------------------
# Property 5: CLIP encoder shape contract
# For any batch of image tensors of shape (B, C, H, W) in float32 [0, 1],
# the CLIPEncoder.preprocess_tensor() shall return a tensor of shape
# (B, 3, 224, 224).
# **Validates: Requirements 3.4**
# ---------------------------------------------------------------------------

@given(
    batch=_batch_size,
    height=_spatial_dim,
    width=_spatial_dim,
)
@settings(max_examples=100)
def test_clip_preprocess_shape_contract(batch: int, height: int, width: int) -> None:
    """CLIPEncoder.preprocess_tensor() always returns (B, 3, 224, 224)
    for any valid (B, 3, H, W) float32 input in [0, 1]."""
    encoder = CLIPEncoder()
    img = torch.rand(batch, 3, height, width)
    out = encoder.preprocess_tensor(img)
    assert out.shape == (batch, 3, 224, 224), (
        f"Expected shape ({batch}, 3, 224, 224), got {out.shape}"
    )


# ---------------------------------------------------------------------------
# Property 6: CLIP preprocessing preserves gradient graph
# For any image tensor with requires_grad=True, the CLIPEncoder preprocessing
# shall produce a (B, 3, 224, 224) tensor that retains the gradient graph
# (requires_grad remains True).
# **Validates: Requirements 3.3**
# ---------------------------------------------------------------------------

@given(
    batch=_batch_size,
    height=_spatial_dim,
    width=_spatial_dim,
)
@settings(max_examples=100)
def test_clip_preprocess_gradient_preservation(
    batch: int, height: int, width: int,
) -> None:
    """CLIPEncoder.preprocess_tensor() preserves requires_grad=True and
    produces a (B, 3, 224, 224) output for any valid input."""
    encoder = CLIPEncoder()
    img = torch.rand(batch, 3, height, width, requires_grad=True)
    out = encoder.preprocess_tensor(img)
    assert out.requires_grad is True, "Gradient graph was not preserved"
    assert out.shape == (batch, 3, 224, 224), (
        f"Expected shape ({batch}, 3, 224, 224), got {out.shape}"
    )


# ---------------------------------------------------------------------------
# Mocked ImageEngine helpers for Property Tests 1–4
# ---------------------------------------------------------------------------

import math
import torch.nn as nn
from cloak.image.engine import ImageEngine
from cloak.models import IMAGE_STRENGTH_PROFILES


class _MockCLIPEncoder:
    """Mock CLIP encoder that returns differentiable embeddings.

    Uses a simple linear projection from flattened pixel values so that
    gradients flow back through the encoding for PGD backpropagation.
    """

    def __init__(self, device=None):
        self._device = device or torch.device("cpu")
        # Fixed random projection matrix (seeded for reproducibility)
        gen = torch.Generator().manual_seed(42)
        self._proj = torch.randn(3 * 224 * 224, 512, generator=gen)

    def encode(self, image: torch.Tensor) -> torch.Tensor:
        # Differentiable resize → flatten → project → normalize
        resized = torch.nn.functional.interpolate(
            image, size=(224, 224), mode="bilinear", align_corners=False,
        )
        flat = resized.reshape(resized.shape[0], -1)  # (B, 3*224*224)
        proj = self._proj.to(flat.device)
        emb = flat @ proj  # (B, 512) — differentiable
        return torch.nn.functional.normalize(emb, dim=-1)

    def encode_text(self, text: str) -> torch.Tensor:
        # Return a deterministic embedding based on text hash
        gen = torch.Generator().manual_seed(hash(text) % (2**31))
        emb = torch.randn(1, 512, generator=gen)
        return torch.nn.functional.normalize(emb, dim=-1)

    def preprocess_tensor(self, image: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.interpolate(
            image, size=(224, 224), mode="bilinear", align_corners=False,
        )


class _MockLPIPSNet(nn.Module):
    """Mock LPIPS network that returns a small constant."""

    def forward(self, x, y):
        return torch.tensor([[[[0.01]]]])


def _make_mocked_engine(config=None):
    """Create an ImageEngine with mocked CLIP and LPIPS."""
    if config is None:
        config = IMAGE_STRENGTH_PROFILES[Strength.medium]
    # Override pgd_iterations to keep tests fast
    config = ImageConfig(
        epsilon=config.epsilon,
        pgd_iterations=2,
        pgd_alpha=config.pgd_alpha,
        clip_model=config.clip_model,
        clip_pretrained=config.clip_pretrained,
        max_lpips=config.max_lpips,
        min_ssim=config.min_ssim,
        lpips_lambda=config.lpips_lambda,
        resize_max=config.resize_max,
    )
    engine = ImageEngine(config)
    engine._device = torch.device("cpu")
    engine._clip_encoder = _MockCLIPEncoder()
    engine._lpips_net = _MockLPIPSNet()
    return engine


# Strategy: random image tensors with small spatial dims for speed
_img_hw_small = st.integers(min_value=8, max_value=32)


# ---------------------------------------------------------------------------
# Property 1: Pixel range preservation
# **Validates: Requirements 1.4**
# ---------------------------------------------------------------------------

@given(
    height=_img_hw_small,
    width=_img_hw_small,
    seed=st.integers(min_value=0, max_value=2**31),
)
@settings(max_examples=100, deadline=None)
def test_pixel_range_preservation(height: int, width: int, seed: int) -> None:
    """For any valid image tensor with values in [0, 1], cloaking shall
    produce output in [0, 1]."""
    rng = np.random.default_rng(seed)
    image = torch.from_numpy(
        rng.random((3, height, width), dtype=np.float64).astype(np.float32),
    )
    engine = _make_mocked_engine()
    cloaked, _metrics = engine.cloak(image)
    assert cloaked.min().item() >= 0.0, (
        f"Pixel value below 0: {cloaked.min().item()}"
    )
    assert cloaked.max().item() <= 1.0, (
        f"Pixel value above 1: {cloaked.max().item()}"
    )


# ---------------------------------------------------------------------------
# Property 2: L-infinity perturbation bound
# **Validates: Requirements 1.2**
# ---------------------------------------------------------------------------

@given(
    height=_img_hw_small,
    width=_img_hw_small,
    seed=st.integers(min_value=0, max_value=2**31),
)
@settings(max_examples=100, deadline=None)
def test_linf_perturbation_bound(height: int, width: int, seed: int) -> None:
    """For any valid image tensor and ImageConfig with epsilon, max absolute
    difference <= epsilon (with small floating-point tolerance)."""
    rng = np.random.default_rng(seed)
    image = torch.from_numpy(
        rng.random((3, height, width), dtype=np.float64).astype(np.float32),
    )
    engine = _make_mocked_engine()
    epsilon = engine.config.epsilon
    cloaked, _metrics = engine.cloak(image)
    max_diff = (cloaked - image).abs().max().item()
    assert max_diff <= epsilon + 1e-6, (
        f"L-inf perturbation {max_diff} exceeds epsilon {epsilon} + tolerance"
    )


# ---------------------------------------------------------------------------
# Property 3: Shape preservation
# **Validates: Requirements 1.3**
# ---------------------------------------------------------------------------

@given(
    height=_img_hw_small,
    width=_img_hw_small,
    seed=st.integers(min_value=0, max_value=2**31),
)
@settings(max_examples=100, deadline=None)
def test_shape_preservation(height: int, width: int, seed: int) -> None:
    """For any valid image tensor of shape (C, H, W), output has identical shape."""
    rng = np.random.default_rng(seed)
    image = torch.from_numpy(
        rng.random((3, height, width), dtype=np.float64).astype(np.float32),
    )
    engine = _make_mocked_engine()
    cloaked, _metrics = engine.cloak(image)
    assert cloaked.shape == image.shape, (
        f"Shape mismatch: input {image.shape}, output {cloaked.shape}"
    )


# ---------------------------------------------------------------------------
# Property 4: Metrics completeness
# **Validates: Requirements 2.1, 2.5, 10.1**
# ---------------------------------------------------------------------------

@given(
    height=_img_hw_small,
    width=_img_hw_small,
    seed=st.integers(min_value=0, max_value=2**31),
)
@settings(max_examples=100, deadline=None)
def test_metrics_completeness(height: int, width: int, seed: int) -> None:
    """For any valid image tensor, cloaking returns ImageMetrics with all 4
    fields as finite floats."""
    rng = np.random.default_rng(seed)
    image = torch.from_numpy(
        rng.random((3, height, width), dtype=np.float64).astype(np.float32),
    )
    engine = _make_mocked_engine()
    _cloaked, metrics = engine.cloak(image)
    assert isinstance(metrics.clip_cosine_similarity, float), "clip_cosine_similarity not float"
    assert isinstance(metrics.lpips, float), "lpips not float"
    assert isinstance(metrics.ssim, float), "ssim not float"
    assert isinstance(metrics.perturbation_l_inf, float), "perturbation_l_inf not float"
    assert math.isfinite(metrics.clip_cosine_similarity), "clip_cosine_similarity not finite"
    assert math.isfinite(metrics.lpips), "lpips not finite"
    assert math.isfinite(metrics.ssim), "ssim not finite"
    assert math.isfinite(metrics.perturbation_l_inf), "perturbation_l_inf not finite"


# ---------------------------------------------------------------------------
# Property 15: Strength profile monotonicity
# **Validates: Requirements 11.3**
# ---------------------------------------------------------------------------

_STRENGTH_ORDER = [Strength.low, Strength.medium, Strength.high]
_STRENGTH_PAIRS = [
    (a, b)
    for i, a in enumerate(_STRENGTH_ORDER)
    for b in _STRENGTH_ORDER[i + 1 :]
]


@given(pair=st.sampled_from(_STRENGTH_PAIRS))
@settings(max_examples=100)
def test_strength_profile_monotonicity(pair: tuple) -> None:
    """For any pair of strength profiles where strength_a < strength_b,
    epsilon_a < epsilon_b, pgd_iterations_a <= pgd_iterations_b,
    max_lpips_a < max_lpips_b, min_ssim_a > min_ssim_b."""
    strength_a, strength_b = pair
    cfg_a = IMAGE_STRENGTH_PROFILES[strength_a]
    cfg_b = IMAGE_STRENGTH_PROFILES[strength_b]

    assert cfg_a.epsilon < cfg_b.epsilon, (
        f"epsilon not monotonic: {strength_a.value}={cfg_a.epsilon} "
        f">= {strength_b.value}={cfg_b.epsilon}"
    )
    assert cfg_a.pgd_iterations <= cfg_b.pgd_iterations, (
        f"pgd_iterations not monotonic: {strength_a.value}={cfg_a.pgd_iterations} "
        f"> {strength_b.value}={cfg_b.pgd_iterations}"
    )
    assert cfg_a.max_lpips < cfg_b.max_lpips, (
        f"max_lpips not monotonic: {strength_a.value}={cfg_a.max_lpips} "
        f">= {strength_b.value}={cfg_b.max_lpips}"
    )
    assert cfg_a.min_ssim > cfg_b.min_ssim, (
        f"min_ssim not monotonic: {strength_a.value}={cfg_a.min_ssim} "
        f"<= {strength_b.value}={cfg_b.min_ssim}"
    )


# ---------------------------------------------------------------------------
# Helpers for VideoEngine property tests
# ---------------------------------------------------------------------------

from cloak.video.engine import VideoEngine


def _make_video_engine() -> VideoEngine:
    """Create a VideoEngine with a minimal config (no model downloads)."""
    cfg = VideoConfig(
        image_config=_make_image_config(),
        audio_config=_VALID_AUDIO,
        temporal_warmstart=True,
        max_frames=None,
        frame_skip=1,
    )
    return VideoEngine(cfg)


# Strategy: generate finite floats suitable for metric values
_metric_float = st.floats(min_value=-1.0, max_value=2.0, allow_nan=False, allow_infinity=False)
_positive_metric_float = st.floats(
    min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False,
)


@st.composite
def _image_metrics_list(draw):
    """Generate a non-empty list of ImageMetrics with random finite values."""
    n = draw(st.integers(min_value=1, max_value=20))
    metrics = []
    for _ in range(n):
        m = ImageMetrics(
            clip_cosine_similarity=draw(_metric_float),
            lpips=draw(_positive_metric_float),
            ssim=draw(_positive_metric_float),
            perturbation_l_inf=draw(_positive_metric_float),
        )
        metrics.append(m)
    return metrics


# ---------------------------------------------------------------------------
# Property 14: Video metrics aggregation correctness
# For any non-empty list of ImageMetrics, the VideoEngine aggregation shall
# produce correct mean/min/max values.
# **Validates: Requirements 10.3, 10.4**
# ---------------------------------------------------------------------------

@given(frame_metrics=_image_metrics_list())
@settings(max_examples=100)
def test_video_metrics_aggregation_correctness(
    frame_metrics: list[ImageMetrics],
) -> None:
    """For any non-empty list of ImageMetrics, _aggregate_metrics produces
    mean_clip_cosine_similarity == mean(clip_cosine_similarity),
    mean_lpips == mean(lpips), mean_ssim == mean(ssim),
    min_ssim == min(ssim), max_lpips == max(lpips)."""
    engine = _make_video_engine()
    result = engine._aggregate_metrics(frame_metrics, audio_metrics=None)

    n = len(frame_metrics)
    expected_mean_clip = sum(m.clip_cosine_similarity for m in frame_metrics) / n
    expected_mean_lpips = sum(m.lpips for m in frame_metrics) / n
    expected_mean_ssim = sum(m.ssim for m in frame_metrics) / n
    expected_min_ssim = min(m.ssim for m in frame_metrics)
    expected_max_lpips = max(m.lpips for m in frame_metrics)

    assert result.mean_clip_cosine_similarity == pytest.approx(expected_mean_clip, abs=1e-9), (
        f"mean_clip: got {result.mean_clip_cosine_similarity}, expected {expected_mean_clip}"
    )
    assert result.mean_lpips == pytest.approx(expected_mean_lpips, abs=1e-9), (
        f"mean_lpips: got {result.mean_lpips}, expected {expected_mean_lpips}"
    )
    assert result.mean_ssim == pytest.approx(expected_mean_ssim, abs=1e-9), (
        f"mean_ssim: got {result.mean_ssim}, expected {expected_mean_ssim}"
    )
    assert result.min_ssim == pytest.approx(expected_min_ssim, abs=1e-9), (
        f"min_ssim: got {result.min_ssim}, expected {expected_min_ssim}"
    )
    assert result.max_lpips == pytest.approx(expected_max_lpips, abs=1e-9), (
        f"max_lpips: got {result.max_lpips}, expected {expected_max_lpips}"
    )
