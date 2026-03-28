"""Generate deterministic test CSV data for effectiveness testing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_test_csv(path: Path, n_rows: int = 500, seed: int = 42) -> Path:
    """Create a CSV with correlated numerical features and a binary target.

    Columns:
    - ``feature_1`` … ``feature_5``: correlated numerical columns
    - ``category_1``, ``category_2``: categorical columns
    - ``target``: binary column derived from a linear combination of features

    Parameters
    ----------
    path : Path
        Output file path for the CSV.
    n_rows : int
        Number of rows (default 500).
    seed : int
        Random seed for reproducibility (default 42).

    Returns
    -------
    Path
        The written file path.
    """
    path = Path(path)
    rng = np.random.default_rng(seed)

    # Correlated numerical features via Cholesky decomposition
    mean = np.zeros(5)
    # Build a correlation matrix with known off-diagonal correlations
    corr = np.array([
        [1.0, 0.8, 0.3, 0.1, 0.0],
        [0.8, 1.0, 0.5, 0.2, 0.1],
        [0.3, 0.5, 1.0, 0.6, 0.2],
        [0.1, 0.2, 0.6, 1.0, 0.4],
        [0.0, 0.1, 0.2, 0.4, 1.0],
    ])
    L = np.linalg.cholesky(corr)
    raw = rng.standard_normal((n_rows, 5))
    features = raw @ L.T  # shape (n_rows, 5)

    # Categorical columns
    cat1 = rng.choice(["A", "B", "C", "D"], size=n_rows)
    cat2 = rng.choice(["X", "Y", "Z"], size=n_rows)

    # Binary target from linear combination + noise
    weights = np.array([0.5, -0.3, 0.4, -0.2, 0.1])
    logits = features @ weights + rng.normal(0, 0.3, size=n_rows)
    target = (logits > 0).astype(int)

    df = pd.DataFrame(
        {
            "feature_1": features[:, 0],
            "feature_2": features[:, 1],
            "feature_3": features[:, 2],
            "feature_4": features[:, 3],
            "feature_5": features[:, 4],
            "category_1": cat1,
            "category_2": cat2,
            "target": target,
        }
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
