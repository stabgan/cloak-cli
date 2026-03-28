"""Structural perturbation — insert invisible Unicode characters to fragment BPE tokenization."""

from __future__ import annotations

import numpy as np

ZERO_WIDTH_CHARS = [
    "\u200b",  # zero-width space
    "\u200c",  # zero-width non-joiner
    "\u200d",  # zero-width joiner
    "\ufeff",  # zero-width no-break space
]

INVISIBLE_WHITESPACE = [
    "\u2000",  # en quad
    "\u2001",  # em quad
    "\u2002",  # en space
    "\u2003",  # em space
    "\u200a",  # hair space
]

ALL_INVISIBLE = ZERO_WIDTH_CHARS + INVISIBLE_WHITESPACE


class StructuralPerturber:
    """Insert invisible Unicode characters at token boundaries to disrupt BPE tokenization."""

    def __init__(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def perturb(self, text: str) -> tuple[str, int]:
        """Insert zero-width chars at token boundaries.

        Returns (perturbed_text, chars_inserted).
        Empty text returns (text, 0).
        """
        if not text:
            return text, 0

        boundaries = self._find_token_boundaries(text)
        if not boundaries:
            return text, 0

        chars_inserted = 0
        # Build result by inserting zero-width chars at boundary positions.
        # Process boundaries in reverse order so earlier indices stay valid.
        result = list(text)
        for pos in reversed(boundaries):
            zw_char = self._rng.choice(ZERO_WIDTH_CHARS)
            result.insert(pos, zw_char)
            chars_inserted += 1

        return "".join(result), chars_inserted

    def _find_token_boundaries(self, text: str) -> list[int]:
        """Identify positions where BPE tokenizers would likely split.

        Simple heuristic: boundaries at word boundaries (spaces), punctuation
        boundaries, and between different character classes (letter→digit, etc.).

        Returns a sorted list of unique boundary indices (positions *between*
        characters where an invisible char should be inserted).
        """
        if len(text) < 2:
            return []

        boundaries: set[int] = set()

        for i in range(1, len(text)):
            prev = text[i - 1]
            curr = text[i]

            # Word boundary: transition involving a space
            if prev == " " or curr == " ":
                # Insert right after the space (before the next word)
                if prev == " " and curr != " ":
                    boundaries.add(i)
                continue

            # Punctuation boundary
            if prev.isalnum() and not curr.isalnum() and not curr.isspace():
                boundaries.add(i)
                continue
            if not prev.isalnum() and not prev.isspace() and curr.isalnum():
                boundaries.add(i)
                continue

            # Character class transition: letter ↔ digit
            if prev.isalpha() and curr.isdigit():
                boundaries.add(i)
                continue
            if prev.isdigit() and curr.isalpha():
                boundaries.add(i)
                continue

            # Case transition: lower → upper (camelCase boundaries)
            if prev.islower() and curr.isupper():
                boundaries.add(i)
                continue

        return sorted(boundaries)
