"""Property-based tests for TabularEngine."""

from __future__ import annotations

import numpy as np
import pandas as pd
from hypothesis import given, settings, assume
import hypothesis.strategies as st

from cloak.models import TabularConfig, Strength, TABULAR_STRENGTH_PROFILES
from cloak.tabular.engine import TabularEngine


# ---------------------------------------------------------------------------
# Helpers — Hypothesis strategies for DataFrames
# ---------------------------------------------------------------------------

def _numerical_dataframe_strategy(
    min_cols: int = 3,
    max_cols: int = 5,
    min_rows: int = 30,
    max_rows: int = 100,
):
    """Strategy that produces DataFrames with only numerical columns."""

    @st.composite
    def _build(draw):
        n_cols = draw(st.integers(min_value=min_cols, max_value=max_cols))
        n_rows = draw(st.integers(min_value=min_rows, max_value=max_rows))
        data: dict[str, np.ndarray] = {}
        for i in range(n_cols):
            col_name = f"num_{i}"
            low = draw(st.floats(min_value=-1e4, max_value=0, allow_nan=False, allow_infinity=False))
            high = low + draw(st.floats(min_value=1.0, max_value=1e4, allow_nan=False, allow_infinity=False))
            rng = np.random.default_rng(draw(st.integers(min_value=0, max_value=2**31)))
            data[col_name] = rng.uniform(low, high, size=n_rows)
        return pd.DataFrame(data)

    return _build()


def _mixed_dataframe_strategy(
    min_num_cols: int = 2,
    max_num_cols: int = 4,
    min_cat_cols: int = 1,
    max_cat_cols: int = 3,
    min_rows: int = 30,
    max_rows: int = 100,
):
    """Strategy that produces DataFrames with numerical + categorical columns."""

    @st.composite
    def _build(draw):
        n_num = draw(st.integers(min_value=min_num_cols, max_value=max_num_cols))
        n_cat = draw(st.integers(min_value=min_cat_cols, max_value=max_cat_cols))
        n_rows = draw(st.integers(min_value=min_rows, max_value=max_rows))
        rng = np.random.default_rng(draw(st.integers(min_value=0, max_value=2**31)))

        data: dict[str, list | np.ndarray] = {}
        for i in range(n_num):
            col_name = f"num_{i}"
            low = draw(st.floats(min_value=-1e4, max_value=0, allow_nan=False, allow_infinity=False))
            high = low + draw(st.floats(min_value=1.0, max_value=1e4, allow_nan=False, allow_infinity=False))
            data[col_name] = rng.uniform(low, high, size=n_rows)

        cat_pools = [
            ["alpha", "beta", "gamma", "delta", "epsilon"],
            ["red", "green", "blue", "yellow"],
            ["cat", "dog", "bird", "fish", "rabbit"],
        ]
        for i in range(n_cat):
            col_name = f"cat_{i}"
            pool = cat_pools[i % len(cat_pools)]
            data[col_name] = rng.choice(pool, size=n_rows).tolist()

        return pd.DataFrame(data)

    return _build()


def _categorical_dataframe_strategy(
    min_cols: int = 1,
    max_cols: int = 3,
    min_rows: int = 30,
    max_rows: int = 100,
):
    """Strategy that produces DataFrames with only categorical columns."""

    @st.composite
    def _build(draw):
        n_cols = draw(st.integers(min_value=min_cols, max_value=max_cols))
        n_rows = draw(st.integers(min_value=min_rows, max_value=max_rows))
        rng = np.random.default_rng(draw(st.integers(min_value=0, max_value=2**31)))

        cat_pools = [
            ["alpha", "beta", "gamma", "delta", "epsilon"],
            ["red", "green", "blue", "yellow"],
            ["cat", "dog", "bird", "fish", "rabbit"],
        ]
        data: dict[str, list] = {}
        for i in range(n_cols):
            col_name = f"cat_{i}"
            pool = cat_pools[i % len(cat_pools)]
            data[col_name] = rng.choice(pool, size=n_rows).tolist()

        return pd.DataFrame(data)

    return _build()


# Default medium config for tests
_MEDIUM_CONFIG = TABULAR_STRENGTH_PROFILES[Strength.medium]


# ---------------------------------------------------------------------------
# Property 12: Tabular numerical range clamping
# **Validates: Requirements 8.6**
# ---------------------------------------------------------------------------

@given(df=_numerical_dataframe_strategy())
@settings(max_examples=100)
def test_numerical_range_clamping(df: pd.DataFrame) -> None:
    """All perturbed numerical values stay within original [min, max]."""
    engine = TabularEngine(_MEDIUM_CONFIG, seed=42)
    perturbed, metrics = engine.cloak(df)

    for col in df.columns:
        col_min = df[col].min()
        col_max = df[col].max()
        assert perturbed[col].min() >= col_min - 1e-9, (
            f"Column {col}: min {perturbed[col].min()} < original min {col_min}"
        )
        assert perturbed[col].max() <= col_max + 1e-9, (
            f"Column {col}: max {perturbed[col].max()} > original max {col_max}"
        )
    assert metrics.values_out_of_range == 0


# ---------------------------------------------------------------------------
# Property 11: Tabular macro statistics preservation
# **Validates: Requirements 8.4, 8.5**
# ---------------------------------------------------------------------------

@given(df=_numerical_dataframe_strategy())
@settings(max_examples=100)
def test_macro_stats_preserved(df: pd.DataFrame) -> None:
    """Mean deviation < macro_tolerance and std deviation < 2 * macro_tolerance per column."""
    config = _MEDIUM_CONFIG
    engine = TabularEngine(config, seed=42)
    _, metrics = engine.cloak(df)

    for col, dev in metrics.mean_deviation.items():
        assert dev < config.macro_tolerance, (
            f"Column {col}: mean deviation {dev:.4f} >= tolerance {config.macro_tolerance}"
        )
    for col, dev in metrics.std_deviation.items():
        assert dev < config.macro_tolerance * 2, (
            f"Column {col}: std deviation {dev:.4f} >= 2*tolerance {config.macro_tolerance * 2}"
        )


# ---------------------------------------------------------------------------
# Property 13: Tabular no NaN/Inf introduction
# **Validates: Requirements 8.8**
# ---------------------------------------------------------------------------

@given(df=_numerical_dataframe_strategy())
@settings(max_examples=100)
def test_no_nan_inf_introduced(df: pd.DataFrame) -> None:
    """NaN count is unchanged and no Inf values exist in output."""
    engine = TabularEngine(_MEDIUM_CONFIG, seed=42)
    perturbed, _ = engine.cloak(df)

    for col in df.columns:
        orig_nan = df[col].isna().sum()
        pert_nan = perturbed[col].isna().sum()
        assert pert_nan == orig_nan, (
            f"Column {col}: NaN count changed from {orig_nan} to {pert_nan}"
        )
        assert not np.any(np.isinf(perturbed[col].values)), (
            f"Column {col}: Inf values found in output"
        )


# ---------------------------------------------------------------------------
# Property 14: Tabular shape preservation
# **Validates: Requirements 8.9**
# ---------------------------------------------------------------------------

@given(df=_mixed_dataframe_strategy())
@settings(max_examples=100)
def test_shape_preserved(df: pd.DataFrame) -> None:
    """Output shape equals input shape."""
    engine = TabularEngine(_MEDIUM_CONFIG, seed=42)
    perturbed, _ = engine.cloak(df)
    assert perturbed.shape == df.shape, (
        f"Shape changed from {df.shape} to {perturbed.shape}"
    )


# ---------------------------------------------------------------------------
# Property 15: Non-targeted column invariance
# **Validates: Requirements 8.10**
# ---------------------------------------------------------------------------

@given(df=_numerical_dataframe_strategy(min_cols=2, max_cols=4))
@settings(max_examples=100)
def test_non_targeted_columns_unchanged(df: pd.DataFrame) -> None:
    """A constant column (std=0) is not perturbed and remains identical."""
    # Add a constant numerical column — engine should skip it
    df = df.copy()
    df["constant_col"] = 42.0
    engine = TabularEngine(_MEDIUM_CONFIG, seed=42)
    perturbed, _ = engine.cloak(df)
    pd.testing.assert_series_equal(
        perturbed["constant_col"], df["constant_col"], check_names=True
    )


# ---------------------------------------------------------------------------
# Property 16: Categorical closed-set constraint
# **Validates: Requirements 8.11**
# ---------------------------------------------------------------------------

@given(df=_mixed_dataframe_strategy())
@settings(max_examples=100)
def test_categorical_closed_set(df: pd.DataFrame) -> None:
    """Unique values in perturbed categorical columns are a subset of original."""
    engine = TabularEngine(_MEDIUM_CONFIG, seed=42)
    perturbed, _ = engine.cloak(df)

    cat_cols = [c for c in df.columns if c.startswith("cat_")]
    for col in cat_cols:
        orig_set = set(df[col].dropna().unique())
        pert_set = set(perturbed[col].dropna().unique())
        assert pert_set.issubset(orig_set), (
            f"Column {col}: new values {pert_set - orig_set} introduced"
        )


# ---------------------------------------------------------------------------
# Property 17: Categorical frequency distribution bound
# **Validates: Requirements 8.12**
# ---------------------------------------------------------------------------

@given(df=_categorical_dataframe_strategy(min_rows=50, max_rows=100))
@settings(max_examples=100)
def test_categorical_frequency_bound(df: pd.DataFrame) -> None:
    """Frequency distribution changes by no more than 20% per column."""
    engine = TabularEngine(_MEDIUM_CONFIG, seed=42)
    perturbed, _ = engine.cloak(df)

    for col in df.columns:
        orig_freq = df[col].value_counts(normalize=True)
        pert_freq = perturbed[col].value_counts(normalize=True)
        # Align indices
        all_vals = set(orig_freq.index) | set(pert_freq.index)
        for val in all_vals:
            o = orig_freq.get(val, 0.0)
            p = pert_freq.get(val, 0.0)
            assert abs(o - p) <= 0.20 + 1e-9, (
                f"Column {col}, value '{val}': freq changed from {o:.3f} to {p:.3f} "
                f"(delta {abs(o - p):.3f} > 0.20)"
            )
