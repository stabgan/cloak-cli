"""Text cloaking engine — orchestrates homoglyph, semantic, and structural perturbation layers."""

from __future__ import annotations

import warnings

from cloak.exceptions import ModelNotAvailableError
from cloak.models import TextConfig, TextMetrics
from cloak.text.homoglyph import HomoglyphInjector
from cloak.text.structural import StructuralPerturber


class TextEngine:
    """Apply layered text perturbations based on configured methods."""

    def __init__(self, config: TextConfig, seed: int | None = None) -> None:
        self.config = config
        self.seed = seed
        self._homoglyph = HomoglyphInjector(config.homoglyph_density, seed=seed)
        self._structural = StructuralPerturber(seed=seed)
        self._semantic: object | None = None  # lazy-loaded

    def cloak(self, text: str) -> tuple[str, TextMetrics]:
        """Apply layered text perturbations based on configured methods.

        Methods are applied in order: homoglyph → semantic → structural.
        Returns ``(cloaked_text, metrics)``.
        """
        if not text:
            return text, TextMetrics(0, 0, 1.0, 0)

        result = text
        homoglyphs_injected = 0
        tokens_shifted = 0
        sbert_similarity = 1.0
        zero_width_added = 0

        methods = self.config.methods

        if "homoglyph" in methods:
            result, homoglyphs_injected = self._homoglyph.inject(result)

        if "semantic" in methods:
            try:
                shifter = self._get_semantic_shifter()
                result, tokens_shifted, sbert_similarity = shifter.shift(result)
            except ModelNotAvailableError:
                if len(methods) == 1:
                    raise
                # Fall back silently when other methods are also active
                warnings.warn("Semantic shifting unavailable, skipping.")

        if "structural" in methods:
            result, zero_width_added = self._structural.perturb(result)

        metrics = TextMetrics(
            homoglyphs_injected=homoglyphs_injected,
            tokens_shifted=tokens_shifted,
            sbert_similarity=sbert_similarity,
            zero_width_chars_added=zero_width_added,
        )
        return result, metrics

    def _get_semantic_shifter(self):
        """Lazy-load the SemanticShifter on first use."""
        if self._semantic is None:
            from cloak.text.semantic import SemanticShifter

            self._semantic = SemanticShifter(
                llm_model=self.config.llm_model,
                edit_budget=self.config.semantic_edit_budget,
                sbert_threshold=self.config.sbert_threshold,
            )
        return self._semantic
