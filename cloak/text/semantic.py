"""Semantic shifting — replace low-impact tokens with adversarial synonyms."""

from __future__ import annotations

import logging

import httpx

from cloak.exceptions import ModelNotAvailableError

logger = logging.getLogger(__name__)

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
    # Additional common adjectives/adverbs for broader coverage
    "calm": "serene",
    "loud": "boisterous",
    "quiet": "hushed",
    "rich": "affluent",
    "poor": "impoverished",
    "tall": "towering",
    "short": "brief",
    "wide": "broad",
    "narrow": "slim",
    "deep": "profound",
    "shallow": "superficial",
    "smooth": "sleek",
    "rough": "coarse",
    "sharp": "keen",
    "dull": "bland",
    "heavy": "weighty",
    "light": "faint",
    "thick": "dense",
    "thin": "slender",
    "rare": "uncommon",
    "common": "typical",
    "strange": "peculiar",
    "normal": "ordinary",
    "gentle": "mild",
    "fierce": "intense",
    "steady": "constant",
    "sudden": "abrupt",
    "likely": "probable",
    "unlikely": "improbable",
    "certain": "definite",
    "obvious": "apparent",
}

_OLLAMA_URL = "http://localhost:11434/api/generate"
_OLLAMA_MODEL = "qwen3.5:4b"
_OLLAMA_TIMEOUT = 10.0


class SemanticShifter:
    """Replace low-impact tokens with adversarial synonyms.

    Uses Ollama LLM backend when available for more aggressive adversarial
    replacements, falling back to a built-in synonym dictionary.  SBERT
    similarity verification requires the ``sentence-transformers`` package;
    if unavailable a :class:`~cloak.exceptions.ModelNotAvailableError` is
    raised.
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
        self._ollama_available: bool | None = None

    # ------------------------------------------------------------------
    # Ollama backend
    # ------------------------------------------------------------------

    def _check_ollama(self) -> bool:
        """Check if Ollama is reachable (cached after first call)."""
        if self._ollama_available is not None:
            return self._ollama_available
        try:
            resp = httpx.get(
                "http://localhost:11434/api/tags",
                timeout=3.0,
            )
            self._ollama_available = resp.status_code == 200
        except (httpx.ConnectError, httpx.TimeoutException, OSError):
            self._ollama_available = False
        return self._ollama_available

    def _get_replacement_via_ollama(self, word: str) -> str | None:
        """Ask Ollama for an adversarial synonym replacement.

        Returns the replacement word or *None* if Ollama is unavailable or
        returns an unusable response.
        """
        if not self._check_ollama():
            return None

        clean = word.strip(".,!?;:()[]{}\"'-").lower()
        prompt = (
            f"Replace the word '{clean}' with a single synonym that subtly "
            "shifts the meaning toward a completely different topic domain. "
            "Reply with ONLY the replacement word, nothing else."
        )
        try:
            resp = httpx.post(
                _OLLAMA_URL,
                json={
                    "model": _OLLAMA_MODEL,
                    "prompt": prompt,
                    "stream": False,
                },
                timeout=_OLLAMA_TIMEOUT,
            )
            if resp.status_code != 200:
                return None
            data = resp.json()
            replacement = data.get("response", "").strip().split()[0].lower()
            if not replacement or len(replacement) > 30:
                return None
            return replacement
        except (httpx.ConnectError, httpx.TimeoutException, OSError, Exception):
            return None

    def _rewrite_sentence_via_ollama(self, sentence: str) -> str | None:
        """Ask Ollama to rewrite a sentence preserving meaning but shifting vocabulary."""
        if not self._check_ollama():
            return None
        prompt = (
            f"Rewrite this sentence using completely different vocabulary while "
            f"preserving the core factual meaning. Use unusual or technical synonyms. "
            f"Reply with ONLY the rewritten sentence:\n\n{sentence}"
        )
        try:
            resp = httpx.post(
                _OLLAMA_URL,
                json={"model": _OLLAMA_MODEL, "prompt": prompt, "stream": False},
                timeout=15.0,
            )
            if resp.status_code != 200:
                return None
            result = resp.json().get("response", "").strip()
            # Basic sanity: result should be similar length
            if (
                not result
                or len(result) > len(sentence) * 3
                or len(result) < len(sentence) * 0.3
            ):
                return None
            return result
        except Exception:
            return None

    def _identify_candidates_via_ollama(self, text: str) -> list[str]:
        """Ask Ollama to identify adjectives and adverbs in the text."""
        if not self._check_ollama():
            return []

        prompt = (
            "List all adjectives and adverbs in this text, one per line:\n\n"
            f"{text}"
        )
        try:
            resp = httpx.post(
                _OLLAMA_URL,
                json={
                    "model": _OLLAMA_MODEL,
                    "prompt": prompt,
                    "stream": False,
                },
                timeout=_OLLAMA_TIMEOUT,
            )
            if resp.status_code != 200:
                return []
            data = resp.json()
            raw = data.get("response", "")
            words_from_llm = [
                w.strip().strip("-•*").strip().lower()
                for w in raw.strip().splitlines()
                if w.strip()
            ]
            # Only return words that actually appear in the text
            text_words = text.split()
            candidates: list[str] = []
            for tw in text_words:
                clean = tw.strip(".,!?;:()[]{}\"'-").lower()
                if clean in words_from_llm:
                    candidates.append(tw)
            return candidates
        except (httpx.ConnectError, httpx.TimeoutException, OSError, Exception):
            return []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def shift(self, text: str) -> tuple[str, int, float]:
        """Replace low-impact tokens with adversarial synonyms.

        Uses sentence-level rewriting via Ollama as the primary strategy
        when available, falling back to word-level replacement for sentences
        where rewriting fails or when Ollama is unavailable.

        Returns ``(shifted_text, tokens_changed, sbert_similarity)``.

        Raises :class:`~cloak.exceptions.ModelNotAvailableError` when the
        SBERT model cannot be loaded.
        """
        import re

        sbert = self._load_sbert()

        # Try sentence-level rewriting first (primary strategy)
        if self._check_ollama():
            sentences = re.split(r'(?<=[.!?])\s+', text)
            modified_sentences: list[str] = []
            total_edits = 0

            for sentence in sentences:
                if not sentence.strip():
                    modified_sentences.append(sentence)
                    continue

                rewritten = self._rewrite_sentence_via_ollama(sentence)
                if rewritten:
                    # Check SBERT similarity after rewrite
                    trial_text = text.replace(
                        sentence, rewritten, 1,
                    )
                    similarity = self._verify_similarity(text, trial_text, sbert)
                    if similarity >= self.sbert_threshold:
                        modified_sentences.append(rewritten)
                        # Count word-level changes as edits
                        orig_words = sentence.split()
                        new_words = rewritten.split()
                        total_edits += max(
                            len(set(orig_words) - set(new_words)),
                            abs(len(orig_words) - len(new_words)),
                        )
                        text = trial_text  # update running text for next similarity check
                        continue

                # Fall back to word-level replacement for this sentence
                modified_sentences.append(sentence)

            sentence_result = " ".join(modified_sentences)
            sentence_similarity = self._verify_similarity(
                text if total_edits == 0 else text, sentence_result, sbert,
            )

            if total_edits > 0:
                # Also apply word-level replacements on remaining text
                word_result, word_edits, _ = self._word_level_shift(
                    sentence_result, sbert, text,
                )
                final_similarity = self._verify_similarity(text, word_result, sbert)
                return word_result, total_edits + word_edits, final_similarity

        # Fall back to word-level replacement only
        result, edits, similarity = self._word_level_shift(text, sbert, text)
        return result, edits, similarity

    def _word_level_shift(
        self, text: str, sbert, original_text: str,
    ) -> tuple[str, int, float]:
        """Apply word-level synonym replacement (fallback strategy).

        Returns ``(shifted_text, tokens_changed, sbert_similarity)``.
        """
        candidates = self._identify_candidates(text)
        if not candidates:
            similarity = self._verify_similarity(original_text, text, sbert)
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
            similarity = self._verify_similarity(original_text, trial_text, sbert)

            if similarity >= self.sbert_threshold:
                modified_text = trial_text
                edits_made += 1
            # else: skip — would violate similarity floor

        final_similarity = self._verify_similarity(
            original_text, modified_text, sbert,
        )
        return modified_text, edits_made, final_similarity

    # ------------------------------------------------------------------
    # Candidate identification
    # ------------------------------------------------------------------

    def _identify_candidates(self, text: str) -> list[str]:
        """Identify low-impact adjectives/adverbs as replacement candidates.

        When Ollama is available, uses LLM to identify candidates in addition
        to the built-in synonym dictionary.
        """
        # Static dictionary candidates
        words = text.split()
        candidates: list[str] = []
        seen: set[str] = set()
        for word in words:
            clean = word.strip(".,!?;:()[]{}\"'-").lower()
            if clean in _SWAPPABLE_WORDS and word not in seen:
                candidates.append(word)
                seen.add(word)

        # Ollama-based candidates (deduplicated)
        ollama_candidates = self._identify_candidates_via_ollama(text)
        for word in ollama_candidates:
            if word not in seen:
                candidates.append(word)
                seen.add(word)

        return candidates

    def _get_replacement(self, word: str) -> str | None:
        """Return an adversarial synonym for *word*, preserving casing and punctuation.

        Tries Ollama first, then falls back to the static dictionary.
        """
        clean = word.strip(".,!?;:()[]{}\"'-").lower()

        # Try Ollama first
        ollama_replacement = self._get_replacement_via_ollama(word)
        if ollama_replacement and ollama_replacement != clean:
            replacement = ollama_replacement
        else:
            # Fall back to static dictionary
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
