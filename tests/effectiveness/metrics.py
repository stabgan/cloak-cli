"""Measurement utilities for effectiveness tests — WER and semantic similarity."""

from __future__ import annotations

import re
import string


def measure_wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate via Levenshtein distance on normalised word sequences.

    Both strings are lowercased and stripped of punctuation before comparison.
    Returns 0.0 for identical (normalised) strings.  WER = (S + I + D) / len(ref_words).
    """
    ref_words = _normalise(reference)
    hyp_words = _normalise(hypothesis)

    if not ref_words:
        return 0.0 if not hyp_words else float(len(hyp_words))

    n = len(ref_words)
    m = len(hyp_words)

    # Dynamic-programming Levenshtein on word sequences
    dp: list[list[int]] = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,      # deletion
                dp[i][j - 1] + 1,      # insertion
                dp[i - 1][j - 1] + cost,  # substitution
            )

    return dp[n][m] / n


def measure_semantic_similarity(text_a: str, text_b: str) -> float:
    """Cosine similarity between SBERT embeddings.

    Uses ``sentence-transformers`` with the ``all-MiniLM-L6-v2`` model.
    Returns a float in [-1, 1].  ~1.0 for semantically identical strings.
    """
    # Lazy import to avoid loading the model at module level
    from sentence_transformers import SentenceTransformer  # type: ignore[import-untyped]

    model = _get_sbert_model()
    embeddings = model.encode([text_a, text_b], convert_to_numpy=True)

    # Cosine similarity
    a, b = embeddings[0], embeddings[1]
    dot = float((a * b).sum())
    norm_a = float((a * a).sum() ** 0.5)
    norm_b = float((b * b).sum() ** 0.5)

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot / (norm_a * norm_b)


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

_PUNCT_RE = re.compile(f"[{re.escape(string.punctuation)}]")

_sbert_model = None


def _get_sbert_model():  # noqa: ANN202
    """Lazy-load and cache the SBERT model."""
    global _sbert_model  # noqa: PLW0603
    if _sbert_model is None:
        from sentence_transformers import SentenceTransformer  # type: ignore[import-untyped]

        _sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _sbert_model


def _normalise(text: str) -> list[str]:
    """Lowercase, strip punctuation, split into words."""
    text = text.lower()
    text = _PUNCT_RE.sub("", text)
    return text.split()
