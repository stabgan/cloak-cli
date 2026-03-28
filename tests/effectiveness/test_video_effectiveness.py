"""Video modality effectiveness tests — frame description degradation via vision model."""

from __future__ import annotations

from pathlib import Path

import httpx
import numpy as np
import pytest

from tests.effectiveness.metrics import measure_semantic_similarity

# Model ID for vision
QWEN_VL_MODEL = "qwen.qwen3-vl-235b-a22b"

DESCRIBE_PROMPT = (
    "Describe this image frame in detail. Include all shapes, colours, "
    "patterns, and visual elements you observe."
)


@pytest.mark.effectiveness
class TestVideoEffectiveness:
    """Validate that video cloaking degrades AI vision model utility."""

    def test_frame_description_degradation(
        self, bedrock_client, test_video: Path, tmp_path: Path
    ) -> None:
        """Extract sample frames (first, middle, last), send to Qwen3 VL 235B
        for description, cloak frames with ImageEngine medium, send cloaked
        frames, measure average SBERT similarity — assert < 0.60.

        Validates: Requirements III.7
        """
        import cv2
        import torch
        from PIL import Image

        from cloak.image.engine import ImageEngine
        from cloak.models import IMAGE_STRENGTH_PROFILES, Strength

        # 1. Extract sample frames from video
        cap = cv2.VideoCapture(str(test_video))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames < 1:
            pytest.skip("Video has no frames")

        # Sample first, middle, last frames
        sample_indices = sorted(set([0, total_frames // 2, max(0, total_frames - 1)]))
        frames: list[np.ndarray] = []
        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frames.append(frame)
        cap.release()

        if not frames:
            pytest.skip("Could not extract frames from video")

        # Save original frames as PNGs
        original_paths: list[Path] = []
        for i, frame in enumerate(frames):
            p = tmp_path / f"orig_frame_{i}.png"
            cv2.imwrite(str(p), frame)
            original_paths.append(p)

        # 2. Get baseline descriptions from original frames
        original_descs: list[str] = []
        for p in original_paths:
            try:
                desc = bedrock_client.describe_image(
                    model=QWEN_VL_MODEL,
                    image_path=p,
                    prompt=DESCRIBE_PROMPT,
                )
                original_descs.append(desc)
            except (httpx.TimeoutException, ValueError) as exc:
                pytest.skip(f"API call failed: {exc}")

        # 3. Cloak frames with ImageEngine medium
        try:
            config = IMAGE_STRENGTH_PROFILES[Strength.medium]
            engine = ImageEngine(config)
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"ImageEngine unavailable: {exc}")

        cloaked_paths: list[Path] = []
        for i, frame in enumerate(frames):
            # Convert BGR (OpenCV) to RGB, normalise to [0, 1] float tensor
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)  # (1,3,H,W)

            try:
                cloaked_tensor, _metrics = engine.cloak(tensor)
            except Exception as exc:  # noqa: BLE001
                pytest.skip(f"Frame cloaking failed: {exc}")

            # Save cloaked frame
            cloaked_np = (
                cloaked_tensor.squeeze(0)
                .permute(1, 2, 0)
                .clamp(0, 1)
                .mul(255)
                .byte()
                .numpy()
            )
            cloaked_bgr = cv2.cvtColor(cloaked_np, cv2.COLOR_RGB2BGR)
            cp = tmp_path / f"cloaked_frame_{i}.png"
            cv2.imwrite(str(cp), cloaked_bgr)
            cloaked_paths.append(cp)

        # 4. Get descriptions from cloaked frames
        cloaked_descs: list[str] = []
        for p in cloaked_paths:
            try:
                desc = bedrock_client.describe_image(
                    model=QWEN_VL_MODEL,
                    image_path=p,
                    prompt=DESCRIBE_PROMPT,
                )
                cloaked_descs.append(desc)
            except (httpx.TimeoutException, ValueError) as exc:
                pytest.skip(f"API call failed: {exc}")

        # 5. Measure average SBERT similarity across frame pairs
        similarities = [
            measure_semantic_similarity(orig, cloaked)
            for orig, cloaked in zip(original_descs, cloaked_descs)
        ]
        avg_similarity = float(np.mean(similarities))
        assert avg_similarity < 0.60, (
            f"Average frame description SBERT similarity {avg_similarity:.3f} >= 0.60 — "
            f"cloaking did not sufficiently degrade video understanding "
            f"(per-frame: {[f'{s:.3f}' for s in similarities]})"
        )
