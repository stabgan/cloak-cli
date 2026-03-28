"""Tabular modality effectiveness tests — ML accuracy drop and correlation degradation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.mark.effectiveness
class TestTabularEffectiveness:
    """Validate that tabular cloaking degrades ML model utility."""

    def test_ml_accuracy_drop(self, test_csv: Path) -> None:
        """Train RandomForestClassifier on original CSV, measure cross-validated
        accuracy, cloak with TabularEngine medium, train on cloaked data —
        assert accuracy drop > 0.20.

        Validates: Requirements III.6
        """
        sklearn = pytest.importorskip("sklearn")
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import cross_val_score

        from cloak.models import TABULAR_STRENGTH_PROFILES, Strength
        from cloak.tabular.engine import TabularEngine

        # 1. Load original data
        df = pd.read_csv(test_csv)
        feature_cols = [c for c in df.columns if c.startswith("feature_")]
        X_orig = df[feature_cols].values
        y = df["target"].values

        # 2. Baseline accuracy on original data
        clf_orig = RandomForestClassifier(n_estimators=50, random_state=42)
        scores_orig = cross_val_score(clf_orig, X_orig, y, cv=5, scoring="accuracy")
        acc_orig = float(np.mean(scores_orig))

        # 3. Cloak the data with medium strength
        config = TABULAR_STRENGTH_PROFILES[Strength.medium]
        engine = TabularEngine(config, seed=42)
        cloaked_df, _metrics = engine.cloak(df)

        # 4. Accuracy on cloaked data
        X_cloaked = cloaked_df[feature_cols].values
        clf_cloaked = RandomForestClassifier(n_estimators=50, random_state=42)
        scores_cloaked = cross_val_score(clf_cloaked, X_cloaked, y, cv=5, scoring="accuracy")
        acc_cloaked = float(np.mean(scores_cloaked))

        # 5. Assert accuracy drop
        drop = acc_orig - acc_cloaked
        assert drop > 0.20, (
            f"ML accuracy drop {drop:.3f} <= 0.20 "
            f"(original={acc_orig:.3f}, cloaked={acc_cloaked:.3f}) — "
            f"cloaking did not sufficiently degrade ML utility"
        )

    def test_correlation_matrix_degradation(self, test_csv: Path) -> None:
        """Compute correlation matrices of original and cloaked numerical
        columns, assert Frobenius norm distance increased.

        Validates: Requirements III.9
        """
        from cloak.models import TABULAR_STRENGTH_PROFILES, Strength
        from cloak.tabular.engine import TabularEngine

        # 1. Load original data
        df = pd.read_csv(test_csv)
        feature_cols = [c for c in df.columns if c.startswith("feature_")]

        # 2. Original correlation matrix
        corr_orig = df[feature_cols].corr().values

        # 3. Cloak the data
        config = TABULAR_STRENGTH_PROFILES[Strength.medium]
        engine = TabularEngine(config, seed=42)
        cloaked_df, _metrics = engine.cloak(df)

        # 4. Cloaked correlation matrix
        corr_cloaked = cloaked_df[feature_cols].corr().values

        # 5. Frobenius norm of the difference
        frob_distance = float(np.linalg.norm(corr_orig - corr_cloaked, "fro"))
        assert frob_distance > 0.0, (
            f"Frobenius norm distance {frob_distance:.6f} == 0 — "
            f"cloaking did not change the correlation structure at all"
        )
