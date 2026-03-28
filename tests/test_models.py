"""Tests for cloak.models — enums, configs, profiles, metrics, and results."""

from pathlib import Path

import pytest

from cloak.models import (
    AUDIO_STRENGTH_PROFILES,
    TABULAR_STRENGTH_PROFILES,
    TEXT_STRENGTH_PROFILES,
    AudioConfig,
    AudioMetrics,
    CloakResult,
    Modality,
    Strength,
    TabularConfig,
    TabularMetrics,
    TextConfig,
    TextMetrics,
    TextMethod,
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

    def test_audio_epsilon_increases_with_strength(self):
        eps = [AUDIO_STRENGTH_PROFILES[s].epsilon for s in (Strength.low, Strength.medium, Strength.high)]
        assert eps[0] < eps[1] < eps[2]

    def test_text_density_increases_with_strength(self):
        d = [TEXT_STRENGTH_PROFILES[s].homoglyph_density for s in (Strength.low, Strength.medium, Strength.high)]
        assert d[0] < d[1] < d[2]

    def test_tabular_tolerance_increases_with_strength(self):
        t = [TABULAR_STRENGTH_PROFILES[s].macro_tolerance for s in (Strength.low, Strength.medium, Strength.high)]
        assert t[0] < t[1] < t[2]

    def test_all_audio_profiles_validate(self):
        for cfg in AUDIO_STRENGTH_PROFILES.values():
            cfg.validate()

    def test_all_text_profiles_validate(self):
        for cfg in TEXT_STRENGTH_PROFILES.values():
            cfg.validate()

    def test_all_tabular_profiles_validate(self):
        for cfg in TABULAR_STRENGTH_PROFILES.values():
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
