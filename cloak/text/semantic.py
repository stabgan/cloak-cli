"""Semantic shifting — replace low-impact tokens with adversarial synonyms."""

from __future__ import annotations

from cloak.exceptions import ModelNotAvailableError

# Lightweight synonym dictionary used as a fallback when no LLM is available.
# Maps common low-impact adjectives/adverbs to near-synonyms.
_SWAPPABLE_WORDS: dict[str, str] = {
    "good": "decent",
    "great": "solid",
    "nice": "pleasant",
    "bad": "poor",
    "big": "large",
    "small": "tiny",
    "fast": "swift",
    "slow": "gradual",
    "new": "recent",
    "old": "aged",
    "easy": "simple",
    "hard": "tough",
    "important": "significant",
    "simple": "basic",
    "complex": "intricate",
    "quick": "rapid",
    "very": "quite",
    "really": "truly",
    "just": "merely",
    "often": "frequently",
    "always": "consistently",
    "never": "rarely",
    "beautiful": "attractive",
    "ugly": "unsightly",
    "happy": "content",
    "sad": "melancholy",
    "strong": "robust",
    "weak": "fragile",
    "bright": "vivid",
    "dark": "dim",
    "clean": "pristine",
    "dirty": "grimy",
    "hot": "warm",
    "cold": "chilly",
    "large": "substantial",
    "tiny": "minuscule",
    "modern": "contemporary",
    "ancient": "archaic",
    "elegant": "refined",
    "clever": "ingenious",
    "effective": "potent",
    "powerful": "formidable",
}


class SemanticShifter:
    """Replace low-impact tokens with adversarial synonyms.

    Uses a built-in synonym dictionary as a lightweight fallback when no LLM
    is available.  SBERT similarity verification requires the
    ``sentence-transformers`` package; if unavailable a
    :class:`~cloak.exceptions.ModelNotAvailableError` is raised.
    """

    def __init__(
        self,
        llm_model: str,
        edit_budget: float,
        sbert_threshold: float,
    ) -> None:
        self.llm_model = llm_model
        self.edit_budget = edit_budget
        self.sbert_threshold = sbert_threshold
        self._sbert_model: object | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def shift(self, text: str) -> tuple[str, int, float]:
        """Replace low-impact tokens with adversarial synonyms.

        Returns ``(shifted_text, tokens_changed, sbert_similarity)``.

        Raises :class:`~cloak.exceptions.ModelNotAvailableError` when the
        SBERT model cannot be loaded.
        """
        sbert = self._load_sbert()

        candidates = self._identify_candidates(text)
        if not candidates:
            similarity = self._verify_similarity(text, text, sbert)
            return text, 0, similarity

        tokens = text.split()
        max_edits = max(1, int(len(tokens) * self.edit_budget))

        modified_text = text
        edits_made = 0

        # Try more candidates than needed in case some are skipped.
        for candidate in candidates[: max_edits * 2]:
            if edits_made >= max_edits:
                break

            replacement = self._get_replacement(candidate)
            if not replacement or replacement == candidate:
                continue

            trial_text = modified_text.replace(candidate, replacement, 1)
            similarity = self._verify_similarity(text, trial_text, sbert)

            if similarity >= self.sbert_threshold:
                modified_text = trial_text
                edits_made += 1
            # else: skip — would violate similarity floor

        final_similarity = self._verify_similarity(text, modified_text, sbert)
        return modified_text, edits_made, final_similarity

    # ------------------------------------------------------------------
    # Candidate identification
    # ------------------------------------------------------------------

    def _identify_candidates(self, text: str) -> list[str]:
        """Identify low-impact adjectives/adverbs as replacement candidates.

        Uses the built-in synonym dictionary as a lightweight heuristic.
        """
        words = text.split()
        candidates: list[str] = []
        for word in words:
            clean = word.strip(".,!?;:()[]{}\"'-").lower()
            if clean in _SWAPPABLE_WORDS:
                candidates.append(word)
        return candidates

    def _get_replacement(self, word: str) -> str | None:
        """Return an adversarial synonym for *word*, preserving casing and punctuation."""
        clean = word.strip(".,!?;:()[]{}\"'-").lower()
        replacement = _SWAPPABLE_WORDS.get(clean)
        if replacement is None:
            return None

        # Preserve original casing of the first letter.
        if word and word[0].isupper():
            replacement = replacement.capitalize()

        # Preserve leading/trailing punctuation from the original token.
        stripped = word.strip(".,!?;:()[]{}\"'-")
        # Find where the stripped content starts and ends in the original.
        start_idx = word.index(stripped[0]) if stripped else 0
        prefix = word[:start_idx]
        suffix = word[start_idx + len(stripped):]
        return prefix + replacement + suffix

    # ------------------------------------------------------------------
    # SBERT similarity
    # ------------------------------------------------------------------

    def _load_sbert(self):
        """Load the SBERT model for similarity verification."""
        if self._sbert_model is not None:
            return self._sbert_model
        try:
            from sentence_transformers import SentenceTransformer

            self._sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
            return self._sbert_model
        except (ImportError, Exception) as exc:
            raise ModelNotAvailableError(
                f"SBERT model not available: {exc}. "
                "Install with: pip install sentence-transformers"
            ) from exc

    def _verify_similarity(self, original: str, modified: str, sbert_model) -> float:
        """Compute SBERT cosine similarity between *original* and *modified*."""
        import numpy as np

        embeddings = sbert_model.encode([original, modified])
        cos_sim = float(
            np.dot(embeddings[0], embeddings[1])
            / (np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1]) + 1e-10)
        )
        return cos_sim
