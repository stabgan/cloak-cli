"""Unit tests for CLIPEncoder — preprocessing, shape, gradient, and error handling.

Requirements: 3.3, 3.4, 3.6, 15.4
"""

from __future__ import annotations

import sys
from unittest.mock import patch

import pytest
import torch

from cloak.exceptions import ModelNotAvailableError
from cloak.image.clip_encoder import CLIPEncoder


class TestPreprocessTensorShape:
    """Test that preprocess_tensor produces the correct output shape."""

    def test_single_image_shape(self) -> None:
        """A single 3×64×64 image should produce (1, 3, 224, 224)."""
        encoder = CLIPEncoder()
        img = torch.rand(1, 3, 64, 64)
        out = encoder.preprocess_tensor(img)
        assert out.shape == (1, 3, 224, 224)

    def test_batch_shape(self) -> None:
        """A batch of 4 images should produce (4, 3, 224, 224)."""
        encoder = CLIPEncoder()
        img = torch.rand(4, 3, 128, 96)
        out = encoder.preprocess_tensor(img)
        assert out.shape == (4, 3, 224, 224)

    def test_non_square_input(self) -> None:
        """Non-square input (3, 50, 200) should still resize to (B, 3, 224, 224)."""
        encoder = CLIPEncoder()
        img = torch.rand(2, 3, 50, 200)
        out = encoder.preprocess_tensor(img)
        assert out.shape == (2, 3, 224, 224)

    def test_already_224(self) -> None:
        """Input already at 224×224 should pass through with correct shape."""
        encoder = CLIPEncoder()
        img = torch.rand(1, 3, 224, 224)
        out = encoder.preprocess_tensor(img)
        assert out.shape == (1, 3, 224, 224)

    def test_output_dtype_float32(self) -> None:
        """Output should remain float32."""
        encoder = CLIPEncoder()
        img = torch.rand(1, 3, 32, 32)
        out = encoder.preprocess_tensor(img)
        assert out.dtype == torch.float32


class TestPreprocessTensorGradient:
    """Test that preprocess_tensor preserves the gradient graph (Req 3.3)."""

    def test_requires_grad_preserved(self) -> None:
        """Output should have requires_grad=True when input does."""
        encoder = CLIPEncoder()
        img = torch.rand(1, 3, 64, 64, requires_grad=True)
        out = encoder.preprocess_tensor(img)
        assert out.requires_grad is True

    def test_gradient_flows_back(self) -> None:
        """Gradients should flow from the output back to the input."""
        encoder = CLIPEncoder()
        img = torch.rand(1, 3, 64, 64, requires_grad=True)
        out = encoder.preprocess_tensor(img)
        loss = out.sum()
        loss.backward()
        assert img.grad is not None
        assert img.grad.shape == img.shape


class TestModelNotAvailableError:
    """Test that ModelNotAvailableError is raised when open_clip is missing (Req 3.6)."""

    def test_encode_raises_without_open_clip(self) -> None:
        """encode() should raise ModelNotAvailableError if open_clip cannot be imported."""
        encoder = CLIPEncoder()
        # Ensure the model is not cached
        encoder._model = None

        img = torch.rand(1, 3, 64, 64)

        with patch.dict(sys.modules, {"open_clip": None}):
            with pytest.raises(
                ModelNotAvailableError,
                match="OpenCLIP is not installed",
            ):
                encoder.encode(img)
