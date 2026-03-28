"""Shared test fixtures for Cloak CLI test suite."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def rng():
    """Deterministic RNG for reproducible tests."""
    return np.random.default_rng(42)


@pytest.fixture
def sample_text():
    """Sample English text for text engine tests."""
    return (
        "The quick brown fox jumps over the lazy dog. "
        "Adversarial perturbations are asymmetrically cheap to produce. "
        "This elegant approach solves a modern problem effectively."
    )


@pytest.fixture
def sample_dataframe():
    """Sample DataFrame with numerical and categorical columns."""
    rng = np.random.default_rng(42)
    n = 200
    return pd.DataFrame({
        "age": rng.integers(18, 80, size=n).astype(float),
        "income": rng.normal(50000, 15000, size=n),
        "score": rng.uniform(0, 100, size=n),
        "city": rng.choice(["New York", "London", "Tokyo", "Berlin", "Paris"], size=n),
        "category": rng.choice(["A", "B", "C", "D"], size=n),
    })
