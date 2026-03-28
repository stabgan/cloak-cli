"""Tests for cloak.models — enums, configs, profiles, metrics, and results."""

from pathlib import Path

import pytest

from cloak.models import (
    AUDIO_STRENGTH_PROFILES,
    IMAGE_STRENGTH_PROFILES,
    TABULAR_STRENGTH_PROFILES,
    TEXT_STRENGTH_PROFILES,
    VIDEO_STRENGTH_PROFILES,
    AudioConfig,
    AudioMetrics,
    CloakResult,
    ImageConfig,
    Modality,
    Strength,
    TabularConfig,
    TabularMetrics,
    TextConfig,
    TextMetrics,
    TextMethod,
    VideoConfig,
)


# ---------------------------------------------------------------------------
# Enum tests
# ---------------------------------------------------------------------------

class TestEnums:
    def test_modality_values(self):
        assert Modality.audio.value == "audio"
        assert Modality.text.value == "text"
        assert Modality.tabular.value == "tabular"

    def test_strength_values(self):
        assert Strength.low.value == "low"
        assert Strength.medium.value == "medium"
        assert Strength.high.value == "high"

    def test_text_method_values(self):
        assert TextMethod.homoglyph.value == "homoglyph"
        assert TextMethod.semantic.value == "semantic"
        assert TextMethod.structural.value == "structural"
        assert TextMethod.all.value == "all"

    def test_enums_are_str_enums(self):
        assert isinstance(Modality.audio, str)
        assert isinstance(Strength.low, str)
        assert isinstance(TextMethod.all, str)


# ---------------------------------------------------------------------------
# Config validation tests
# ---------------------------------------------------------------------------

class TestAudioConfigValidation:
    def test_valid_config(self):
        cfg = AUDIO_STRENGTH_PROFILES[Strength.medium]
        cfg.validate()  # should not raise

    def test_epsilon_too_low(self):
        cfg = AudioConfig(
            epsilon=0.00001, pgd_iterations=10, pgd_alpha=0.0002,
            whisper_model="tiny", sample_rate=16000,
            min_pesq=3.5, min_snr_db=35.0, target_segments=False,
        )
        with pytest.raises(ValueError, match="epsilon"):
            cfg.validate()

    def test_epsilon_too_high(self):
        cfg = AudioConfig(
            epsilon=0.1, pgd_iterations=10, pgd_alpha=0.0002,
            whisper_model="tiny", sample_rate=16000,
            min_pesq=3.5, min_snr_db=35.0, target_segments=False,
        )
        with pytest.raises(ValueError, match="epsilon"):
            cfg.validate()


class TestTextConfigValidation:
    def test_valid_config(self):
        cfg = TEXT_STRENGTH_PROFILES[Strength.medium]
        cfg.validate()

    def test_homoglyph_density_too_low(self):
        cfg = TextConfig(
            homoglyph_density=0.001, semantic_edit_budget=0.05,
            sbert_threshold=0.80, llm_model="m", methods=["homoglyph"],
        )
        with pytest.raises(ValueError, match="homoglyph_density"):
            cfg.validate()

    def test_semantic_edit_budget_too_high(self):
        cfg = TextConfig(
            homoglyph_density=0.10, semantic_edit_budget=0.50,
            sbert_threshold=0.80, llm_model="m", methods=["homoglyph"],
        )
        with pytest.raises(ValueError, match="semantic_edit_budget"):
            cfg.validate()

    def test_sbert_threshold_out_of_range(self):
        cfg = TextConfig(
            homoglyph_density=0.10, semantic_edit_budget=0.08,
            sbert_threshold=0.50, llm_model="m", methods=["homoglyph"],
        )
        with pytest.raises(ValueError, match="sbert_threshold"):
            cfg.validate()


class TestTabularConfigValidation:
    def test_valid_config(self):
        cfg = TABULAR_STRENGTH_PROFILES[Strength.medium]
        cfg.validate()

    def test_macro_tolerance_too_low(self):
        cfg = TabularConfig(
            macro_tolerance=0.001, correlation_degradation=0.30,
            categorical_k=3, noise_distribution="gaussian", preserve_range=True,
        )
        with pytest.raises(ValueError, match="macro_tolerance"):
            cfg.validate()

    def test_macro_tolerance_too_high(self):
        cfg = TabularConfig(
            macro_tolerance=0.25, correlation_degradation=0.30,
            categorical_k=3, noise_distribution="gaussian", preserve_range=True,
        )
        with pytest.raises(ValueError, match="macro_tolerance"):
            cfg.validate()


def _make_image_config(**overrides) -> ImageConfig:
    """Helper to build an ImageConfig with sensible defaults, overriding specific fields."""
    defaults = dict(
        epsilon=0.01, pgd_iterations=20, pgd_alpha=0.002,
        clip_model="ViT-B-32", clip_pretrained="openai",
        max_lpips=0.08, min_ssim=0.95, lpips_lambda=10.0, resize_max=1024,
    )
    defaults.update(overrides)
    return ImageConfig(**defaults)


def _make_video_config(
    image_overrides: dict | None = None,
    audio_config: AudioConfig | None = None,
    **overrides,
) -> VideoConfig:
    """Helper to build a VideoConfig with sensible defaults."""
    img_cfg = _make_image_config(**(image_overrides or {}))
    defaults = dict(
        image_config=img_cfg,
        audio_config=audio_config,
        temporal_warmstart=True,
        max_frames=None,
        frame_skip=1,
    )
    defaults.update(overrides)
    return VideoConfig(**defaults)


class TestImageConfigValidation:
    def test_valid_config(self):
        cfg = IMAGE_STRENGTH_PROFILES[Strength.medium]
        cfg.validate()  # should not raise

    def test_all_profiles_validate(self):
        for cfg in IMAGE_STRENGTH_PROFILES.values():
            cfg.validate()

    def test_epsilon_too_low(self):
        cfg = _make_image_config(epsilon=0.0001)
        with pytest.raises(ValueError, match="epsilon"):
            cfg.validate()

    def test_epsilon_too_high(self):
        cfg = _make_image_config(epsilon=0.2)
        with pytest.raises(ValueError, match="epsilon"):
            cfg.validate()

    def test_epsilon_lower_boundary(self):
        cfg = _make_image_config(epsilon=0.001)
        cfg.validate()  # exactly at lower bound

    def test_epsilon_upper_boundary(self):
        cfg = _make_image_config(epsilon=0.1)
        cfg.validate()  # exactly at upper bound

    def test_pgd_iterations_zero(self):
        cfg = _make_image_config(pgd_iterations=0)
        with pytest.raises(ValueError, match="pgd_iterations"):
            cfg.validate()

    def test_pgd_iterations_negative(self):
        cfg = _make_image_config(pgd_iterations=-5)
        with pytest.raises(ValueError, match="pgd_iterations"):
            cfg.validate()

    def test_pgd_iterations_one(self):
        cfg = _make_image_config(pgd_iterations=1)
        cfg.validate()  # minimum valid value

    def test_max_lpips_zero(self):
        cfg = _make_image_config(max_lpips=0.0)
        with pytest.raises(ValueError, match="max_lpips"):
            cfg.validate()

    def test_max_lpips_negative(self):
        cfg = _make_image_config(max_lpips=-0.1)
        with pytest.raises(ValueError, match="max_lpips"):
            cfg.validate()

    def test_max_lpips_too_high(self):
        cfg = _make_image_config(max_lpips=0.6)
        with pytest.raises(ValueError, match="max_lpips"):
            cfg.validate()

    def test_max_lpips_upper_boundary(self):
        cfg = _make_image_config(max_lpips=0.5)
        cfg.validate()  # exactly at upper bound

    def test_min_ssim_too_low(self):
        cfg = _make_image_config(min_ssim=0.4)
        with pytest.raises(ValueError, match="min_ssim"):
            cfg.validate()

    def test_min_ssim_too_high(self):
        cfg = _make_image_config(min_ssim=1.1)
        with pytest.raises(ValueError, match="min_ssim"):
            cfg.validate()

    def test_min_ssim_lower_boundary(self):
        cfg = _make_image_config(min_ssim=0.5)
        cfg.validate()  # exactly at lower bound

    def test_min_ssim_upper_boundary(self):
        cfg = _make_image_config(min_ssim=1.0)
        cfg.validate()  # exactly at upper bound


class TestVideoConfigValidation:
    def test_valid_config(self):
        cfg = VIDEO_STRENGTH_PROFILES[Strength.medium]
        cfg.validate()  # should not raise

    def test_all_profiles_validate(self):
        for cfg in VIDEO_STRENGTH_PROFILES.values():
            cfg.validate()

    def test_delegates_to_image_config_validate(self):
        """VideoConfig.validate() should propagate ImageConfig validation errors."""
        cfg = _make_video_config(image_overrides={"epsilon": 0.0001})
        with pytest.raises(ValueError, match="epsilon"):
            cfg.validate()

    def test_delegates_to_audio_config_validate(self):
        """VideoConfig.validate() should propagate AudioConfig validation errors."""
        bad_audio = AudioConfig(
            epsilon=0.00001, pgd_iterations=10, pgd_alpha=0.0002,
            whisper_model="tiny", sample_rate=16000,
            min_pesq=3.5, min_snr_db=35.0, target_segments=False,
        )
        cfg = _make_video_config(audio_config=bad_audio)
        with pytest.raises(ValueError, match="epsilon"):
            cfg.validate()

    def test_audio_config_none_skips_audio_validation(self):
        cfg = _make_video_config(audio_config=None)
        cfg.validate()  # should not raise

    def test_frame_skip_zero(self):
        cfg = _make_video_config(frame_skip=0)
        with pytest.raises(ValueError, match="frame_skip"):
            cfg.validate()

    def test_frame_skip_negative(self):
        cfg = _make_video_config(frame_skip=-1)
        with pytest.raises(ValueError, match="frame_skip"):
            cfg.validate()

    def test_frame_skip_one(self):
        cfg = _make_video_config(frame_skip=1)
        cfg.validate()  # minimum valid value


# ---------------------------------------------------------------------------
# Strength profile tests
# ---------------------------------------------------------------------------

class TestStrengthProfiles:
    def test_audio_profiles_cover_all_strengths(self):
        for s in Strength:
            assert s in AUDIO_STRENGTH_PROFILES

    def test_text_profiles_cover_all_strengths(self):
        for s in Strength:
            assert s in TEXT_STRENGTH_PROFILES

    def test_tabular_profiles_cover_all_strengths(self):
        for s in Strength:
            assert s in TABULAR_STRENGTH_PROFILES

    def test_image_profiles_cover_all_strengths(self):
        for s in Strength:
            assert s in IMAGE_STRENGTH_PROFILES

    def test_video_profiles_cover_all_strengths(self):
        for s in Strength:
            assert s in VIDEO_STRENGTH_PROFILES

    def test_audio_epsilon_increases_with_strength(self):
        eps = [AUDIO_STRENGTH_PROFILES[s].epsilon for s in (Strength.low, Strength.medium, Strength.high)]
        assert eps[0] < eps[1] < eps[2]

    def test_text_density_increases_with_strength(self):
        d = [TEXT_STRENGTH_PROFILES[s].homoglyph_density for s in (Strength.low, Strength.medium, Strength.high)]
        assert d[0] < d[1] < d[2]

    def test_tabular_tolerance_increases_with_strength(self):
        t = [TABULAR_STRENGTH_PROFILES[s].macro_tolerance for s in (Strength.low, Strength.medium, Strength.high)]
        assert t[0] < t[1] < t[2]

    def test_image_epsilon_increases_with_strength(self):
        eps = [IMAGE_STRENGTH_PROFILES[s].epsilon for s in (Strength.low, Strength.medium, Strength.high)]
        assert eps[0] < eps[1] < eps[2]

    def test_all_audio_profiles_validate(self):
        for cfg in AUDIO_STRENGTH_PROFILES.values():
            cfg.validate()

    def test_all_text_profiles_validate(self):
        for cfg in TEXT_STRENGTH_PROFILES.values():
            cfg.validate()

    def test_all_tabular_profiles_validate(self):
        for cfg in TABULAR_STRENGTH_PROFILES.values():
            cfg.validate()

    def test_all_image_profiles_validate(self):
        for cfg in IMAGE_STRENGTH_PROFILES.values():
            cfg.validate()

    def test_all_video_profiles_validate(self):
        for cfg in VIDEO_STRENGTH_PROFILES.values():
            cfg.validate()


# ---------------------------------------------------------------------------
# Metrics and result tests
# ---------------------------------------------------------------------------

class TestMetrics:
    def test_audio_metrics_fields(self):
        m = AudioMetrics(pesq=3.8, snr_db=40.0, perturbation_l_inf=0.005, estimated_wer_increase=0.45)
        assert m.pesq == 3.8
        assert m.snr_db == 40.0

    def test_text_metrics_fields(self):
        m = TextMetrics(homoglyphs_injected=50, tokens_shifted=10, sbert_similarity=0.85, zero_width_chars_added=30)
        assert m.homoglyphs_injected == 50
        assert m.sbert_similarity == 0.85

    def test_tabular_metrics_fields(self):
        m = TabularMetrics(
            mean_deviation={"col1": 0.02},
            std_deviation={"col1": 0.03},
            correlation_degradation=0.35,
            values_out_of_range=0,
            categorical_swaps=12,
        )
        assert m.correlation_degradation == 0.35
        assert m.values_out_of_range == 0

    def test_cloak_result_defaults(self):
        m = AudioMetrics(pesq=3.8, snr_db=40.0, perturbation_l_inf=0.005, estimated_wer_increase=0.45)
        r = CloakResult(
            input_path=Path("in.wav"),
            output_path=Path("out.wav"),
            modality="audio",
            strength="medium",
            metrics=m,
            elapsed_seconds=2.5,
            success=True,
        )
        assert r.warnings == []
        assert r.success is True

    def test_cloak_result_with_warnings(self):
        m = AudioMetrics(pesq=3.2, snr_db=33.0, perturbation_l_inf=0.005, estimated_wer_increase=0.45)
        r = CloakResult(
            input_path=Path("in.wav"),
            output_path=Path("out.wav"),
            modality="audio",
            strength="medium",
            metrics=m,
            elapsed_seconds=5.0,
            success=True,
            warnings=["PESQ below threshold after retries"],
        )
        assert len(r.warnings) == 1
