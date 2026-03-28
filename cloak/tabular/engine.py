"""Tabular cloaking engine — Gaussian noise and categorical proximity swapping."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from cloak.models import TabularConfig, TabularMetrics


class TabularEngine:
    """Applies bounded Gaussian noise to numerical columns and proximity-based
    swapping to categorical columns, preserving macro statistics while
    destroying micro correlations."""

    def __init__(self, config: TabularConfig, seed: int | None = None) -> None:
        self.config = config
        self._rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Column type detection
    # ------------------------------------------------------------------

    def _detect_column_types(
        self, df: pd.DataFrame
    ) -> tuple[list[str], list[str]]:
        """Auto-detect numerical vs categorical columns.

        Returns ``(numerical_cols, categorical_cols)``.
        Columns with mixed types are skipped with a warning.
        """
        numerical: list[str] = []
        categorical: list[str] = []

        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                numerical.append(col)
            elif (
                pd.api.types.is_string_dtype(df[col])
                or pd.api.types.is_categorical_dtype(df[col])
                or df[col].dtype == object
            ):
                non_null = df[col].dropna()
                if len(non_null) == 0:
                    continue
                if non_null.apply(type).eq(str).all():
                    categorical.append(col)
                else:
                    warnings.warn(
                        f"Column '{col}' has mixed types — skipping.",
                        stacklevel=2,
                    )
        return numerical, categorical

    # ------------------------------------------------------------------
    # Numerical perturbation
    # ------------------------------------------------------------------

    def _perturb_numerical(
        self, df: pd.DataFrame, cols: list[str]
    ) -> pd.DataFrame:
        """Add bounded Gaussian noise preserving macro stats."""
        perturbed = df.copy()

        for col in cols:
            values = df[col].values.astype(float)
            col_mean = np.mean(values)
            col_std = np.std(values)
            col_min = np.min(values)
            col_max = np.max(values)

            if col_std == 0:
                continue  # constant column — nothing to perturb

            # Generate noise with iterative sigma reduction until constraints
            # are satisfied.  The accepted trial becomes the final result.
            sigma = col_std * 0.3
            best = values.copy()
            for _ in range(20):
                noise = self._rng.normal(0, sigma, size=len(values))
                trial = values + noise
                trial = np.clip(trial, col_min, col_max)

                # Zero-mean correction
                mean_shift = np.mean(trial) - col_mean
                trial -= mean_shift
                trial = np.clip(trial, col_min, col_max)

                mean_dev = abs(np.mean(trial) - col_mean) / (
                    abs(col_mean) + 1e-10
                )
                std_dev = abs(np.std(trial) - col_std) / (col_std + 1e-10)
                if (
                    mean_dev < self.config.macro_tolerance
                    and std_dev < self.config.macro_tolerance * 2
                ):
                    best = trial
                    break
                sigma *= 0.75
                best = trial  # keep latest attempt as fallback

            perturbed[col] = best

        return perturbed

    # ------------------------------------------------------------------
    # Categorical swapping
    # ------------------------------------------------------------------

    def _swap_categorical(
        self, df: pd.DataFrame, cols: list[str]
    ) -> pd.DataFrame:
        """Swap categorical values to top-k nearest neighbours."""
        perturbed = df.copy()

        for col in cols:
            unique_values = df[col].dropna().unique().tolist()
            if len(unique_values) < 2:
                continue

            proximity = self._build_proximity_matrix(unique_values)
            neighbours: dict[str, list[str]] = {}
            for i, val in enumerate(unique_values):
                sims = proximity[i].copy()
                sims[i] = -1  # exclude self
                top_k = np.argsort(sims)[-self.config.categorical_k :]
                neighbours[val] = [unique_values[j] for j in top_k]

            # Swap with probability proportional to strength
            swap_rate = self.config.macro_tolerance * 2  # rough proxy
            col_loc = df.columns.get_loc(col)
            for idx in range(len(df)):
                if pd.isna(df[col].iloc[idx]):
                    continue
                if self._rng.random() < swap_rate:
                    original_val = df[col].iloc[idx]
                    if original_val in neighbours:
                        perturbed.iat[idx, col_loc] = self._rng.choice(
                            neighbours[original_val]
                        )

        return perturbed

    def _build_proximity_matrix(self, values: list[str]) -> np.ndarray:
        """Build proximity matrix using character-level Jaccard similarity
        (lightweight proxy — no ML dependency)."""
        n = len(values)
        matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i == j:
                    matrix[i][j] = 1.0
                else:
                    set_i = set(values[i].lower())
                    set_j = set(values[j].lower())
                    if not set_i and not set_j:
                        matrix[i][j] = 1.0
                    else:
                        matrix[i][j] = len(set_i & set_j) / len(
                            set_i | set_j
                        )
        return matrix

    # ------------------------------------------------------------------
    # Orchestrator
    # ------------------------------------------------------------------

    def cloak(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, TabularMetrics]:
        """Apply tabular cloaking: numerical noise + categorical swapping."""
        numerical_cols, categorical_cols = self._detect_column_types(df)

        perturbed = self._perturb_numerical(df, numerical_cols)
        perturbed = self._swap_categorical(perturbed, categorical_cols)

        metrics = self._validate_stats(
            df, perturbed, numerical_cols, categorical_cols
        )
        return perturbed, metrics

    # ------------------------------------------------------------------
    # Stats validation
    # ------------------------------------------------------------------

    def _validate_stats(
        self,
        original: pd.DataFrame,
        perturbed: pd.DataFrame,
        numerical_cols: list[str],
        categorical_cols: list[str],
    ) -> TabularMetrics:
        """Validate all constraints and compute metrics."""
        mean_dev: dict[str, float] = {}
        std_dev: dict[str, float] = {}

        for col in numerical_cols:
            orig_mean = original[col].mean()
            pert_mean = perturbed[col].mean()
            mean_dev[col] = abs(pert_mean - orig_mean) / (
                abs(orig_mean) + 1e-10
            )

            orig_std = original[col].std()
            pert_std = perturbed[col].std()
            std_dev[col] = abs(pert_std - orig_std) / (orig_std + 1e-10)

        # Correlation degradation
        if len(numerical_cols) >= 2:
            orig_corr = original[numerical_cols].corr().values
            pert_corr = perturbed[numerical_cols].corr().values
            mask = ~np.eye(len(numerical_cols), dtype=bool)
            corr_deg = float(
                np.mean(np.abs(orig_corr[mask] - pert_corr[mask]))
            )
        else:
            corr_deg = 0.0

        # Count out-of-range values
        oor = 0
        for col in numerical_cols:
            col_min = original[col].min()
            col_max = original[col].max()
            oor += int(
                ((perturbed[col] < col_min) | (perturbed[col] > col_max)).sum()
            )

        # Count categorical swaps
        cat_swaps = 0
        for col in categorical_cols:
            cat_swaps += int((original[col] != perturbed[col]).sum())

        return TabularMetrics(
            mean_deviation=mean_dev,
            std_deviation=std_dev,
            correlation_degradation=corr_deg,
            values_out_of_range=oor,
            categorical_swaps=cat_swaps,
        )
