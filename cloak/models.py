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
        semantic_edit_budget=0.08,
        sbert_threshold=0.80,
        llm_model="mistral-7b-q4",
        methods=["homoglyph", "semantic", "structural"],
    ),
    Strength.high: TextConfig(
        homoglyph_density=0.15,
        semantic_edit_budget=0.10,
        sbert_threshold=0.75,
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
    metrics: AudioMetrics | TextMetrics | TabularMetrics
    elapsed_seconds: float
    success: bool
    warnings: list[str] = field(default_factory=list)
