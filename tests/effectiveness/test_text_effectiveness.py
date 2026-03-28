"""Text modality effectiveness tests — summarization degradation and RAG embedding distance."""

from __future__ import annotations

import httpx
import pytest

from tests.effectiveness.metrics import measure_semantic_similarity

# Model ID for text summarization
GEMMA_MODEL = "google.gemma-3-27b-it"

SUMMARIZATION_PROMPT = (
    "Summarize the following document in 2-3 sentences. "
    "Focus on the key facts and figures.\n\n{text}"
)


@pytest.mark.effectiveness
class TestTextEffectiveness:
    """Validate that text cloaking degrades AI model utility."""

    def test_summarization_degradation(
        self, bedrock_client, test_document: str
    ) -> None:
        """Send original doc to Gemma 3 27B for summarization, cloak with
        TextEngine medium, send cloaked doc, measure SBERT similarity
        between summaries — assert < 0.70.

        Validates: Requirements III.2
        """
        from cloak.models import TEXT_STRENGTH_PROFILES, Strength
        from cloak.text.engine import TextEngine

        # 1. Baseline summary from original document
        try:
            original_summary = bedrock_client.chat(
                model=GEMMA_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": SUMMARIZATION_PROMPT.format(text=test_document),
                    }
                ],
                max_tokens=256,
            )
        except (httpx.TimeoutException, ValueError) as exc:
            pytest.skip(f"API call failed: {exc}")

        # 2. Cloak the document with medium strength
        config = TEXT_STRENGTH_PROFILES[Strength.medium]
        engine = TextEngine(config, seed=42)
        cloaked_doc, _metrics = engine.cloak(test_document)

        # 3. Summary from cloaked document
        try:
            cloaked_summary = bedrock_client.chat(
                model=GEMMA_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": SUMMARIZATION_PROMPT.format(text=cloaked_doc),
                    }
                ],
                max_tokens=256,
            )
        except (httpx.TimeoutException, ValueError) as exc:
            pytest.skip(f"API call failed: {exc}")

        # 4. Measure degradation
        similarity = measure_semantic_similarity(original_summary, cloaked_summary)
        assert similarity < 0.70, (
            f"Summarization SBERT similarity {similarity:.3f} >= 0.70 — "
            f"cloaking did not sufficiently degrade summarization"
        )

    def test_rag_embedding_distance(self, test_document: str) -> None:
        """Compute SBERT embeddings of original and cloaked documents,
        assert cosine similarity < 0.85.

        This test does NOT need the API — it uses SBERT locally.

        Validates: Requirements III.3
        """
        from cloak.models import TEXT_STRENGTH_PROFILES, Strength
        from cloak.text.engine import TextEngine

        # 1. Cloak the document
        config = TEXT_STRENGTH_PROFILES[Strength.medium]
        engine = TextEngine(config, seed=42)
        cloaked_doc, _metrics = engine.cloak(test_document)

        # 2. Measure embedding similarity
        similarity = measure_semantic_similarity(test_document, cloaked_doc)
        assert similarity < 0.85, (
            f"RAG embedding SBERT similarity {similarity:.3f} >= 0.85 — "
            f"cloaking did not sufficiently shift embeddings"
        )
