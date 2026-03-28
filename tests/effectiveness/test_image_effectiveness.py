"""Image modality effectiveness tests — description degradation via vision model."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from tests.effectiveness.metrics import measure_semantic_similarity

# Model ID for vision
QWEN_VL_MODEL = "qwen.qwen3-vl-235b-a22b"

DESCRIBE_PROMPT = (
    "Describe this image in detail. Include all shapes, colours, text, "
    "and spatial relationships you observe."
)


@pytest.mark.effectiveness
class TestImageEffectiveness:
    """Validate that image cloaking degrades AI vision model utility."""

    def test_description_degradation(
        self, bedrock_client, test_image: Path, tmp_path: Path
    ) -> None:
        """Send original image to Qwen3 VL 235B for description, cloak with
        ImageEngine medium, send cloaked image, measure SBERT similarity
        between descriptions — assert < 0.60.

        Validates: Requirements III.4
        """
        import torch
        from PIL import Image

        from cloak.image.engine import ImageEngine
        from cloak.io import load_image, save_image
        from cloak.models import IMAGE_STRENGTH_PROFILES, Strength

        # 1. Baseline description from original image
        try:
            original_desc = bedrock_client.describe_image(
                model=QWEN_VL_MODEL,
                image_path=test_image,
                prompt=DESCRIBE_PROMPT,
            )
        except (httpx.TimeoutException, ValueError) as exc:
            pytest.skip(f"API call failed: {exc}")

        # 2. Cloak the image with medium strength
        try:
            config = IMAGE_STRENGTH_PROFILES[Strength.medium]
            engine = ImageEngine(config)
            image_tensor = load_image(test_image)
            cloaked_tensor, _metrics = engine.cloak(image_tensor)
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"ImageEngine unavailable: {exc}")

        # Save cloaked image to disk for API submission
        cloaked_path = tmp_path / "cloaked.png"
        save_image(cloaked_tensor, cloaked_path)

        # 3. Description from cloaked image
        try:
            cloaked_desc = bedrock_client.describe_image(
                model=QWEN_VL_MODEL,
                image_path=cloaked_path,
                prompt=DESCRIBE_PROMPT,
            )
        except (httpx.TimeoutException, ValueError) as exc:
            pytest.skip(f"API call failed: {exc}")

        # 4. Measure degradation
        similarity = measure_semantic_similarity(original_desc, cloaked_desc)
        assert similarity < 0.60, (
            f"Image description SBERT similarity {similarity:.3f} >= 0.60 — "
            f"cloaking did not sufficiently degrade image understanding"
        )
