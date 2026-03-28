"""Homoglyph injection — replace Latin characters with visually identical Unicode confusables."""

from __future__ import annotations

import numpy as np

# Confusable mapping: Latin → visually identical Unicode variants
CONFUSABLE_MAP: dict[str, list[str]] = {
    "a": ["\u0430"],  # Cyrillic а
    "e": ["\u0435"],  # Cyrillic е
    "o": ["\u043e"],  # Cyrillic о
    "p": ["\u0440"],  # Cyrillic р
    "c": ["\u0441"],  # Cyrillic с
    "y": ["\u0443"],  # Cyrillic у
    "x": ["\u0445"],  # Cyrillic х
    "A": ["\u0410"],  # Cyrillic А
    "B": ["\u0412"],  # Cyrillic В
    "E": ["\u0415"],  # Cyrillic Е
    "H": ["\u041d"],  # Cyrillic Н
    "K": ["\u041a"],  # Cyrillic К
    "M": ["\u041c"],  # Cyrillic М
    "O": ["\u041e"],  # Cyrillic О
    "P": ["\u0420"],  # Cyrillic Р
    "T": ["\u0422"],  # Cyrillic Т
    "X": ["\u0425"],  # Cyrillic Х
    "0": ["\uff10"],  # Fullwidth 0
    "1": ["\uff11"],  # Fullwidth 1
}


class HomoglyphInjector:
    """Replace Latin characters with visually identical Unicode confusables."""

    def __init__(self, density: float, seed: int | None = None) -> None:
        self.density = density
        self._confusable_map = CONFUSABLE_MAP
        self._rng = np.random.default_rng(seed)

    def inject(self, text: str) -> tuple[str, int]:
        """Replace characters with confusables at target density.

        Returns (perturbed_text, num_replacements).
        """
        if not text:
            return text, 0

        positions = self._select_positions(text)
        if not positions:
            return text, 0

        chars = list(text)
        count = 0
        for pos in positions:
            original_char = chars[pos]
            confusables = self._confusable_map[original_char]
            chars[pos] = self._rng.choice(confusables)
            count += 1

        return "".join(chars), count

    def _select_positions(self, text: str) -> list[int]:
        """Select character positions for replacement, varying density per paragraph.

        Splits text on paragraph boundaries (``\\n\\n``), varies density ±30%
        per paragraph, and selects positions.  Each position is replaced at
        most once.
        """
        # Find all replaceable positions
        replaceable = [i for i, ch in enumerate(text) if ch in self._confusable_map]
        if not replaceable:
            return []

        # Split into paragraphs by double-newline
        paragraphs: list[tuple[int, int]] = []
        start = 0
        parts = text.split("\n\n")
        for part in parts:
            end = start + len(part)
            paragraphs.append((start, end))
            # Account for the "\n\n" separator (except after the last part)
            start = end + 2

        positions_to_replace: list[int] = []
        for para_start, para_end in paragraphs:
            para_replaceable = [i for i in replaceable if para_start <= i < para_end]
            if not para_replaceable:
                continue
            # Vary density ±30% per paragraph
            para_density = self.density * self._rng.uniform(0.7, 1.3)
            para_density = max(0.0, min(1.0, para_density))
            n_replace = int(round(len(para_replaceable) * para_density))
            n_replace = min(n_replace, len(para_replaceable))
            if n_replace <= 0:
                continue
            selected = self._rng.choice(
                para_replaceable, size=n_replace, replace=False
            )
            positions_to_replace.extend(selected.tolist())

        return positions_to_replace
