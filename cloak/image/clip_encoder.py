"""OpenCLIP ViT-B/32 encoder wrapper for differentiable image embeddings.

Provides lazy-loaded CLIP encoding with differentiable preprocessing
(resize + channel normalization) that preserves the gradient graph
for PGD backpropagation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F  # noqa: N812

from cloak.exceptions import ModelNotAvailableError

if TYPE_CHECKING:
    pass

# CLIP ImageNet channel normalization constants
_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class CLIPEncoder:
    """OpenCLIP ViT-B/32 encoder wrapper for differentiable image embeddings.

    Lazy-loads the model on first call to :meth:`encode` and caches it for
    subsequent calls.  All preprocessing (resize, normalize) is implemented
    with differentiable PyTorch ops so gradients flow back through the
    encoder for PGD optimization.

    Parameters
    ----------
    model_name:
        OpenCLIP model architecture name (default ``"ViT-B-32"``).
    pretrained:
        Pretrained weight tag (default ``"openai"``).
    device:
        Target device.  When *None*, CUDA is used if available, else CPU.
    """

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        device: torch.device | None = None,
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self._device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu",
        )
        self._model: torch.nn.Module | None = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_model(self) -> torch.nn.Module:
        """Lazy-load the OpenCLIP model, cache for reuse."""
        if self._model is not None:
            return self._model

        try:
            import open_clip  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ModelNotAvailableError(
                "OpenCLIP is not installed. Install with: pip install open-clip-torch",
            ) from exc

        model, _, _ = open_clip.create_model_and_transforms(
            self.model_name,
            pretrained=self.pretrained,
            device=self._device,
        )
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)

        self._model = model
        return model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def preprocess_tensor(self, image: torch.Tensor) -> torch.Tensor:
        """Apply CLIP preprocessing while preserving the gradient graph.

        Resizes to 224×224 via bilinear interpolation and normalizes
        channels with the standard CLIP ImageNet mean/std.

        Parameters
        ----------
        image:
            Float32 tensor of shape ``(B, C, H, W)`` with values in [0, 1].

        Returns
        -------
        torch.Tensor
            Preprocessed tensor of shape ``(B, 3, 224, 224)``.
        """
        # Differentiable resize — bilinear keeps the gradient graph intact
        resized = F.interpolate(
            image,
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        )

        # Channel normalization (differentiable broadcast)
        mean = torch.tensor(_CLIP_MEAN, device=image.device, dtype=image.dtype).view(
            1, 3, 1, 1,
        )
        std = torch.tensor(_CLIP_STD, device=image.device, dtype=image.dtype).view(
            1, 3, 1, 1,
        )
        return (resized - mean) / std

    def encode_text(self, text: str) -> torch.Tensor:
        """Encode a text string to CLIP text embedding space.

        Returns L2-normalized embedding tensor of shape ``(1, D)``.

        Parameters
        ----------
        text:
            A text string to encode.

        Returns
        -------
        torch.Tensor
            L2-normalized text embedding tensor of shape ``(1, D)``.
        """
        model = self._load_model()
        import open_clip  # type: ignore[import-untyped]

        tokenizer = open_clip.get_tokenizer(self.model_name)
        tokens = tokenizer([text]).to(self._device)
        with torch.no_grad():
            text_features = model.encode_text(tokens)
        return F.normalize(text_features.float(), dim=-1)

    def encode(self, image: torch.Tensor) -> torch.Tensor:
        """Encode image tensor to CLIP embedding space.

        Applies :meth:`preprocess_tensor` internally, then runs the
        visual encoder and L2-normalizes the output embeddings.

        Parameters
        ----------
        image:
            Float32 tensor of shape ``(B, C, H, W)`` with values in [0, 1].

        Returns
        -------
        torch.Tensor
            L2-normalized embedding tensor of shape ``(B, D)``.
        """
        model = self._load_model()
        preprocessed = self.preprocess_tensor(image.to(self._device))
        features = model.encode_image(preprocessed)
        # L2-normalize so cosine similarity == dot product
        return F.normalize(features.float(), dim=-1)
