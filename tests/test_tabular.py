"""Unit tests for TabularEngine."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from cloak.models import Strength, TABULAR_STRENGTH_PROFILES
from cloak.tabular.engine import TabularEngine


_MEDIUM_CONFIG = TABULAR_STRENGTH_PROFILES[Strength.medium]


# ---------------------------------------------------------------------------
# Column type auto-detection
# ---------------------------------------------------------------------------

class TestColumnTypeDetection:
    """Tests for _detect_column_types."""

    def test_detects_numerical_and_categorical(self, sample_dataframe: pd.DataFrame) -> None:
        engine = TabularEngine(_MEDIUM_CONFIG, seed=0)
        numerical, categorical = engine._detect_column_types(sample_dataframe)
        assert set(numerical) == {"age", "income", "score"}
        assert set(categorical) == {"city", "category"}

    def test_mixed_type_column_skipped(self) -> None:
        """A column with mixed int/str values should be skipped with a warning."""
        df = pd.DataFrame({
            "clean_num": [1.0, 2.0, 3.0],
            "mixed": [1, "two", 3],
        })
        engine = TabularEngine(_MEDIUM_CONFIG, seed=0)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            numerical, categorical = engine._detect_column_types(df)
            mixed_warnings = [x for x in w if "mixed" in str(x.message).lower()]
            assert len(mixed_warnings) >= 1
        assert "clean_num" in numerical
        assert "mixed" not in numerical
        assert "mixed" not in categorical


# ---------------------------------------------------------------------------
# Known-seed deterministic test
# ---------------------------------------------------------------------------

class TestDeterministicOutput:
    """Cloaking with a fixed seed produces identical results."""

    def test_fixed_seed_reproducible(self, sample_dataframe: pd.DataFrame) -> None:
        engine1 = TabularEngine(_MEDIUM_CONFIG, seed=123)
        result1, metrics1 = engine1.cloak(sample_dataframe)

        engine2 = TabularEngine(_MEDIUM_CONFIG, seed=123)
        result2, metrics2 = engine2.cloak(sample_dataframe)

        pd.testing.assert_frame_equal(result1, result2)
        assert metrics1 == metrics2


# ---------------------------------------------------------------------------
# Correlation degradation
# ---------------------------------------------------------------------------

class TestCorrelationDegradation:
    """Correlation degradation should be positive for multi-column DataFrames."""

    def test_correlation_degradation_positive(self) -> None:
        rng = np.random.default_rng(99)
        n = 200
        x = rng.normal(0, 1, size=n)
        df = pd.DataFrame({
            "a": x,
            "b": x + rng.normal(0, 0.1, size=n),  # highly correlated
            "c": rng.normal(0, 1, size=n),
        })
        engine = TabularEngine(_MEDIUM_CONFIG, seed=42)
        _, metrics = engine.cloak(df)
        assert metrics.correlation_degradation > 0, (
            "Correlation degradation should be positive for correlated columns"
        )


# ---------------------------------------------------------------------------
# Basic cloaking sanity
# ---------------------------------------------------------------------------

class TestCloakBasic:
    """Basic sanity checks for the cloak() orchestrator."""

    def test_output_shape_matches_input(self, sample_dataframe: pd.DataFrame) -> None:
        engine = TabularEngine(_MEDIUM_CONFIG, seed=42)
        result, _ = engine.cloak(sample_dataframe)
        assert result.shape == sample_dataframe.shape

    def test_metrics_populated(self, sample_dataframe: pd.DataFrame) -> None:
        engine = TabularEngine(_MEDIUM_CONFIG, seed=42)
        _, metrics = engine.cloak(sample_dataframe)
        assert len(metrics.mean_deviation) > 0
        assert len(metrics.std_deviation) > 0
        assert isinstance(metrics.values_out_of_range, int)
        assert isinstance(metrics.categorical_swaps, int)

    def test_no_out_of_range(self, sample_dataframe: pd.DataFrame) -> None:
        engine = TabularEngine(_MEDIUM_CONFIG, seed=42)
        _, metrics = engine.cloak(sample_dataframe)
        assert metrics.values_out_of_range == 0
