"""Core data models, enums, strength profiles, metrics, and result types for Cloak CLI."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class Modality(str, Enum):
    """Supported data modalities."""
    audio = "audio"
    text = "text"
    tabular = "tabular"
    image = "image"
    video = "video"


class Strength(str, Enum):
    """Perturbation strength levels."""
    low = "low"
    medium = "medium"
    high = "high"


class TextMethod(str, Enum):
    """Text perturbation methods."""
    homoglyph = "homoglyph"
    semantic = "semantic"
    structural = "structural"
    all = "all"


# ---------------------------------------------------------------------------
# Configuration dataclasses
# ---------------------------------------------------------------------------

@dataclass
class AudioConfig:
    """Configuration for the audio cloaking engine."""
    epsilon: float
    pgd_iterations: int
    pgd_alpha: float
    whisper_model: str
    sample_rate: int
    min_pesq: float
    min_snr_db: float
    target_segments: bool

    def validate(self) -> None:
        """Validate parameter ranges.

        Raises:
            ValueError: If any parameter is out of its allowed range.
        """
        if not (0.0001 <= self.epsilon <= 0.05):
            raise ValueError(
                f"epsilon must be in [0.0001, 0.05], got {self.epsilon}"
            )


@dataclass
class TextConfig:
    """Configuration for the text cloaking engine."""
    homoglyph_density: float
    semantic_edit_budget: float
    sbert_threshold: float
    llm_model: str
    methods: list[str]

    def validate(self) -> None:
        """Validate parameter ranges.

        Raises:
            ValueError: If any parameter is out of its allowed range.
        """
        if not (0.01 <= self.homoglyph_density <= 0.30):
            raise ValueError(
                f"homoglyph_density must be in [0.01, 0.30], got {self.homoglyph_density}"
            )
        if not (0.01 <= self.semantic_edit_budget <= 0.40):
            raise ValueError(
                f"semantic_edit_budget must be in [0.01, 0.40], got {self.semantic_edit_budget}"
            )
        if not (0.60 <= self.sbert_threshold <= 0.95):
            raise ValueError(
                f"sbert_threshold must be in [0.60, 0.95], got {self.sbert_threshold}"
            )


@dataclass
class TabularConfig:
    """Configuration for the tabular cloaking engine."""
    macro_tolerance: float
    correlation_degradation: float
    categorical_k: int
    noise_distribution: str
    preserve_range: bool

    def validate(self) -> None:
        """Validate parameter ranges.

        Raises:
            ValueError: If any parameter is out of its allowed range.
        """
        if not (0.01 <= self.macro_tolerance <= 0.20):
            raise ValueError(
                f"macro_tolerance must be in [0.01, 0.20], got {self.macro_tolerance}"
            )


@dataclass
class ImageConfig:
    """Configuration for the image cloaking engine."""
    epsilon: float              # L∞ perturbation budget (in [0, 1] scale)
    pgd_iterations: int
    pgd_alpha: float
    clip_model: str             # e.g., "ViT-B-32"
    clip_pretrained: str        # e.g., "openai"
    max_lpips: float
    min_ssim: float
    lpips_lambda: float
    resize_max: int

    def validate(self) -> None:
        """Validate parameter ranges.

        Raises:
            ValueError: If any parameter is out of its allowed range.
        """
        if not (0.001 <= self.epsilon <= 0.1):
            raise ValueError(f"epsilon must be in [0.001, 0.1], got {self.epsilon}")
        if self.pgd_iterations < 1:
            raise ValueError(f"pgd_iterations must be >= 1, got {self.pgd_iterations}")
        if not (0.0 < self.max_lpips <= 0.5):
            raise ValueError(f"max_lpips must be in (0, 0.5], got {self.max_lpips}")
        if not (0.5 <= self.min_ssim <= 1.0):
            raise ValueError(f"min_ssim must be in [0.5, 1.0], got {self.min_ssim}")


@dataclass
class VideoConfig:
    """Configuration for the video cloaking engine."""
    image_config: ImageConfig
    audio_config: AudioConfig | None
    temporal_warmstart: bool
    max_frames: int | None
    frame_skip: int

    def validate(self) -> None:
        """Validate parameter ranges.

        Raises:
            ValueError: If any parameter is out of its allowed range.
        """
        self.image_config.validate()
        if self.audio_config is not None:
            self.audio_config.validate()
        if self.frame_skip < 1:
            raise ValueError(f"frame_skip must be >= 1, got {self.frame_skip}")


# ---------------------------------------------------------------------------
# Strength profiles
# ---------------------------------------------------------------------------

AUDIO_STRENGTH_PROFILES: dict[Strength, AudioConfig] = {
    Strength.low: AudioConfig(
        epsilon=0.001,
        pgd_iterations=10,
        pgd_alpha=0.0002,
        whisper_model="tiny",
        sample_rate=16000,
        min_pesq=3.5,
        min_snr_db=35.0,
        target_segments=False,
    ),
    Strength.medium: AudioConfig(
        epsilon=0.005,
        pgd_iterations=15,
        pgd_alpha=0.0005,
        whisper_model="tiny",
        sample_rate=16000,
        min_pesq=3.5,
        min_snr_db=35.0,
        target_segments=True,
    ),
    Strength.high: AudioConfig(
        epsilon=0.010,
        pgd_iterations=20,
        pgd_alpha=0.001,
        whisper_model="base",
        sample_rate=16000,
        min_pesq=3.5,
        min_snr_db=35.0,
        target_segments=True,
    ),
}

TEXT_STRENGTH_PROFILES: dict[Strength, TextConfig] = {
    Strength.low: TextConfig(
        homoglyph_density=0.05,
        semantic_edit_budget=0.05,
        sbert_threshold=0.85,
        llm_model="mistral-7b-q4",
        methods=["homoglyph", "structural"],
    ),
    Strength.medium: TextConfig(
        homoglyph_density=0.10,
        semantic_edit_budget=0.15,
        sbert_threshold=0.75,
        llm_model="mistral-7b-q4",
        methods=["homoglyph", "semantic", "structural"],
    ),
    Strength.high: TextConfig(
        homoglyph_density=0.15,
        semantic_edit_budget=0.25,
        sbert_threshold=0.70,
        llm_model="mistral-7b-q4",
        methods=["homoglyph", "semantic", "structural"],
    ),
}

TABULAR_STRENGTH_PROFILES: dict[Strength, TabularConfig] = {
    Strength.low: TabularConfig(
        macro_tolerance=0.03,
        correlation_degradation=0.20,
        categorical_k=3,
        noise_distribution="gaussian",
        preserve_range=True,
    ),
    Strength.medium: TabularConfig(
        macro_tolerance=0.05,
        correlation_degradation=0.30,
        categorical_k=3,
        noise_distribution="gaussian",
        preserve_range=True,
    ),
    Strength.high: TabularConfig(
        macro_tolerance=0.10,
        correlation_degradation=0.50,
        categorical_k=3,
        noise_distribution="gaussian",
        preserve_range=True,
    ),
}

IMAGE_STRENGTH_PROFILES: dict[Strength, ImageConfig] = {
    Strength.low: ImageConfig(
        epsilon=2 / 255,
        pgd_iterations=10,
        pgd_alpha=0.5 / 255,
        clip_model="ViT-B-32",
        clip_pretrained="openai",
        max_lpips=0.05,
        min_ssim=0.97,
        lpips_lambda=10.0,
        resize_max=1024,
    ),
    Strength.medium: ImageConfig(
        epsilon=8 / 255,
        pgd_iterations=50,
        pgd_alpha=4 / 255,
        clip_model="ViT-B-32",
        clip_pretrained="openai",
        max_lpips=0.15,
        min_ssim=0.90,
        lpips_lambda=10.0,
        resize_max=1024,
    ),
    Strength.high: ImageConfig(
        epsilon=16 / 255,
        pgd_iterations=100,
        pgd_alpha=8 / 255,
        clip_model="ViT-B-32",
        clip_pretrained="openai",
        max_lpips=0.25,
        min_ssim=0.85,
        lpips_lambda=10.0,
        resize_max=1024,
    ),
}

VIDEO_STRENGTH_PROFILES: dict[Strength, VideoConfig] = {
    Strength.low: VideoConfig(
        image_config=IMAGE_STRENGTH_PROFILES[Strength.low],
        audio_config=AUDIO_STRENGTH_PROFILES[Strength.low],
        temporal_warmstart=True,
        max_frames=None,
        frame_skip=1,
    ),
    Strength.medium: VideoConfig(
        image_config=IMAGE_STRENGTH_PROFILES[Strength.medium],
        audio_config=AUDIO_STRENGTH_PROFILES[Strength.medium],
        temporal_warmstart=True,
        max_frames=None,
        frame_skip=1,
    ),
    Strength.high: VideoConfig(
        image_config=IMAGE_STRENGTH_PROFILES[Strength.high],
        audio_config=AUDIO_STRENGTH_PROFILES[Strength.high],
        temporal_warmstart=True,
        max_frames=None,
        frame_skip=1,
    ),
}


# ---------------------------------------------------------------------------
# Metrics dataclasses
# ---------------------------------------------------------------------------

@dataclass
class AudioMetrics:
    """Quality metrics produced by the audio cloaking engine."""
    pesq: float
    snr_db: float
    perturbation_l_inf: float
    estimated_wer_increase: float


@dataclass
class TextMetrics:
    """Quality metrics produced by the text cloaking engine."""
    homoglyphs_injected: int
    tokens_shifted: int
    sbert_similarity: float
    zero_width_chars_added: int


@dataclass
class TabularMetrics:
    """Quality metrics produced by the tabular cloaking engine."""
    mean_deviation: dict[str, float]
    std_deviation: dict[str, float]
    correlation_degradation: float
    values_out_of_range: int
    categorical_swaps: int


@dataclass
class ImageMetrics:
    """Quality metrics produced by the image cloaking engine."""
    clip_cosine_similarity: float
    lpips: float
    ssim: float
    perturbation_l_inf: float


@dataclass
class VideoMetrics:
    """Quality metrics produced by the video cloaking engine."""
    total_frames: int
    processed_frames: int
    mean_clip_cosine_similarity: float
    mean_lpips: float
    mean_ssim: float
    min_ssim: float
    max_lpips: float
    audio_metrics: AudioMetrics | None
    elapsed_seconds: float


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class CloakResult:
    """Result of a cloaking operation."""
    input_path: Path
    output_path: Path
    modality: str
    strength: str
    metrics: AudioMetrics | TextMetrics | TabularMetrics | ImageMetrics | VideoMetrics
    elapsed_seconds: float
    success: bool
    warnings: list[str] = field(default_factory=list)
