"""Image cloaking engine — PGD adversarial perturbation against OpenCLIP.

Orchestrates the full image cloaking pipeline: PGD optimization against
a CLIP encoder with LPIPS perceptual quality constraints, quality validation,
and automatic retry with reduced epsilon.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F  # noqa: N812

from cloak.exceptions import ModelNotAvailableError
from cloak.image.clip_encoder import CLIPEncoder
from cloak.models import ImageConfig, ImageMetrics

if TYPE_CHECKING:
    pass

_TARGET_CONCEPTS = [
    "a photograph of a sunset over the ocean with golden clouds",
    "an abstract painting with swirling colors and geometric patterns",
    "a dense forest with tall pine trees covered in snow",
    "a busy city street at night with neon signs and traffic",
    "a microscopic view of crystal structures and molecular bonds",
    "a satellite image of a hurricane from space",
    "a vintage black and white photograph of a steam locomotive",
    "a watercolor painting of flowers in a garden",
]


class ImageEngine:
    """PGD-based adversarial image cloaking engine against OpenCLIP.

    Applies PGD adversarial perturbation to shift image embeddings in CLIP
    latent space while preserving visual quality via LPIPS and SSIM constraints.
    Follows the same pattern as AudioEngine: attack → validate → retry.

    Parameters
    ----------
    config:
        Image cloaking configuration specifying epsilon, PGD iterations,
        quality thresholds, and model parameters.
    """

    def __init__(self, config: ImageConfig) -> None:
        self.config = config
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._clip_encoder: CLIPEncoder | None = None
        self._lpips_net: torch.nn.Module | None = None

    # ------------------------------------------------------------------
    # Internal helpers — lazy loading
    # ------------------------------------------------------------------

    def _load_clip_encoder(self) -> CLIPEncoder:
        """Lazy-load the CLIP encoder, cache for reuse."""
        if self._clip_encoder is not None:
            return self._clip_encoder

        self._clip_encoder = CLIPEncoder(
            model_name=self.config.clip_model,
            pretrained=self.config.clip_pretrained,
            device=self._device,
        )
        return self._clip_encoder

    def _load_lpips_net(self) -> torch.nn.Module:
        """Lazy-load the LPIPS network with AlexNet backbone, cache for reuse.

        Raises
        ------
        ModelNotAvailableError
            If the ``lpips`` package is not installed.
        """
        if self._lpips_net is not None:
            return self._lpips_net

        try:
            import lpips as lpips_lib  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ModelNotAvailableError(
                "LPIPS is not installed. Install with: pip install lpips",
            ) from exc

        net = lpips_lib.LPIPS(net="alex", verbose=False).to(self._device)
        net.eval()
        self._lpips_net = net
        return net

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def cloak(
        self,
        image: torch.Tensor,
        init_delta: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ImageMetrics]:
        """Apply PGD adversarial perturbation to an image.

        Includes quality retry logic: if LPIPS exceeds ``max_lpips`` or SSIM
        falls below ``min_ssim``, reduce epsilon by 50% and retry up to 3 times.
        Returns the best result (lowest LPIPS) with a warning if all retries fail.

        Parameters
        ----------
        image:
            Float32 tensor of shape ``(C, H, W)`` with values in [0, 1].
        init_delta:
            Optional warm-start perturbation from a previous frame's converged
            delta, used for video temporal consistency.

        Returns
        -------
        tuple[torch.Tensor, ImageMetrics]
            The cloaked image tensor and quality metrics.
        """
        image = image.to(self._device)
        original = image.detach().clone()

        # Handle oversized images: downscale before PGD, apply at original res
        needs_resize = max(image.shape[-2], image.shape[-1]) > self.config.resize_max
        if needs_resize:
            work_image, scale_factor = self._downscale(image)
            work_delta = None  # discard init_delta for resized images
        else:
            work_image = image
            work_delta = init_delta

        perturbed = self._run_with_retries(work_image, work_delta)

        if needs_resize:
            # Compute delta at working resolution, upscale to original
            delta_small = perturbed - work_image
            delta_full = F.interpolate(
                delta_small.unsqueeze(0),
                size=(image.shape[-2], image.shape[-1]),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
            # Clamp delta to epsilon-ball and valid pixel range
            delta_full = delta_full.clamp(-self.config.epsilon, self.config.epsilon)
            perturbed = (original + delta_full).clamp(0.0, 1.0)

        metrics = self._validate_quality(original, perturbed)
        return perturbed.cpu(), metrics

    def _run_with_retries(
        self,
        image: torch.Tensor,
        init_delta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run PGD with quality-based retry logic.

        If LPIPS exceeds ``max_lpips`` or SSIM falls below ``min_ssim``,
        reduce epsilon by 50% and retry up to 3 times.  Tracks the best
        result (lowest LPIPS) and returns it with a warning if all retries fail.
        """
        epsilon = self.config.epsilon
        best_perturbed: torch.Tensor | None = None
        best_lpips = float("inf")

        max_retries = 3
        for attempt in range(max_retries + 1):
            try:
                perturbed = self._pgd_attack(image, epsilon, init_delta)
            except RuntimeError as exc:
                if "out of memory" in str(exc):
                    warnings.warn(
                        "CUDA out of memory during PGD. Falling back to CPU.",
                        stacklevel=2,
                    )
                    torch.cuda.empty_cache()
                    self._device = torch.device("cpu")
                    image = image.to(self._device)
                    if init_delta is not None:
                        init_delta = init_delta.to(self._device)
                    # Move cached models to CPU
                    self._clip_encoder = None
                    self._lpips_net = None
                    perturbed = self._pgd_attack(image, epsilon, init_delta)
                else:
                    raise

            metrics = self._validate_quality(image, perturbed)

            if metrics.lpips < best_lpips:
                best_lpips = metrics.lpips
                best_perturbed = perturbed.detach().clone()

            if metrics.lpips <= self.config.max_lpips and metrics.ssim >= self.config.min_ssim:
                return perturbed

            if attempt < max_retries:
                epsilon *= 0.8  # reduce epsilon by 20%

        # Return best result with warning
        warnings.warn(
            f"Image quality below threshold after {max_retries} retries. "
            f"Best LPIPS: {best_lpips:.4f}. Returning best result.",
            stacklevel=2,
        )
        assert best_perturbed is not None
        return best_perturbed

    # ------------------------------------------------------------------
    # PGD attack
    # ------------------------------------------------------------------

    def _pgd_attack(
        self,
        image: torch.Tensor,
        epsilon: float,
        init_delta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run targeted PGD optimization against CLIP encoder (Nightshade-style).

        Instead of just pushing away from the original embedding (untargeted),
        pushes toward a completely different concept's embedding (targeted).
        This is 2-5x more effective at the same epsilon budget.

        The combined loss maximizes CLIP embedding similarity to a target
        concept while penalizing LPIPS perceptual distance that exceeds
        the configured threshold.

        Loop invariants maintained at each iteration:
        - ``|delta|_∞ <= epsilon`` (epsilon-ball projection)
        - ``0 <= image + delta <= 1`` (valid pixel range)
        - Gradient is computed fresh each iteration (no stale gradients)

        Parameters
        ----------
        image:
            Float32 tensor of shape ``(C, H, W)`` with values in [0, 1].
        epsilon:
            L-infinity perturbation budget.
        init_delta:
            Optional warm-start perturbation (same shape as *image*).

        Returns
        -------
        torch.Tensor
            Perturbed image tensor with values in [0, 1].
        """
        clip_encoder = self._load_clip_encoder()
        lpips_net = self._load_lpips_net()
        alpha = self.config.pgd_alpha
        iterations = self.config.pgd_iterations
        lpips_lambda = self.config.lpips_lambda
        lpips_threshold = self.config.max_lpips

        # Step 1: Compute target embedding from a different concept
        # Use deterministic target selection based on image pixel content
        pixel_hash = int(image[:, :2, :2].sum().item() * 1e6) % len(_TARGET_CONCEPTS)
        target_text = _TARGET_CONCEPTS[pixel_hash]
        with torch.no_grad():
            target_embedding = clip_encoder.encode_text(target_text)  # (1, D)

        # Step 2: Initialize delta
        if init_delta is not None:
            delta = init_delta.clone().detach().to(self._device).requires_grad_(True)
            delta.data = torch.clamp(delta.data, -epsilon, epsilon)
        else:
            delta = torch.zeros_like(image, requires_grad=True)
            delta.data.uniform_(-epsilon, epsilon)

        # Step 3: PGD optimization loop
        for _i in range(iterations):
            # Compute perturbed image
            perturbed = torch.clamp(image + delta, 0.0, 1.0)

            # Forward pass: CLIP embedding of perturbed image
            perturbed_embedding = clip_encoder.encode(perturbed.unsqueeze(0))  # (1, D)

            # Loss 1: Maximize similarity to target (wrong) concept
            clip_loss = -F.cosine_similarity(
                perturbed_embedding, target_embedding, dim=1,
            ).mean()

            # Loss 2: LPIPS penalty (penalize if perceptual distance exceeds threshold)
            lpips_score = lpips_net(
                image.unsqueeze(0), perturbed.unsqueeze(0),
            ).squeeze()
            lpips_penalty = lpips_lambda * 0.1 * F.relu(lpips_score - lpips_threshold)

            # Combined loss
            total_loss = clip_loss + lpips_penalty
            total_loss.backward()

            # Gradient step
            with torch.no_grad():
                grad_sign = delta.grad.sign()
                delta.data = delta.data - alpha * grad_sign

                # Project back to epsilon-ball
                delta.data = torch.clamp(delta.data, -epsilon, epsilon)

                # Ensure valid pixel range
                delta.data = torch.clamp(image + delta.data, 0.0, 1.0) - image

            delta.grad.zero_()

        return (image + delta.detach()).clamp(0.0, 1.0)

    # ------------------------------------------------------------------
    # Quality validation
    # ------------------------------------------------------------------

    def _validate_quality(
        self,
        original: torch.Tensor,
        perturbed: torch.Tensor,
    ) -> ImageMetrics:
        """Compute all quality metrics for a cloaked image.

        Parameters
        ----------
        original:
            Original image tensor of shape ``(C, H, W)`` in [0, 1].
        perturbed:
            Perturbed image tensor of shape ``(C, H, W)`` in [0, 1].

        Returns
        -------
        ImageMetrics
            Metrics with CLIP cosine similarity, LPIPS, SSIM, and L∞.
        """
        with torch.no_grad():
            clip_encoder = self._load_clip_encoder()
            orig_emb = clip_encoder.encode(original.unsqueeze(0))
            pert_emb = clip_encoder.encode(perturbed.unsqueeze(0))
            clip_cos = float(
                F.cosine_similarity(orig_emb, pert_emb, dim=1).mean().item(),
            )

        lpips_val = self._compute_lpips(original, perturbed)
        ssim_val = self._compute_ssim(original, perturbed)

        diff = (perturbed - original).detach()
        l_inf = float(diff.abs().max().item())

        return ImageMetrics(
            clip_cosine_similarity=clip_cos,
            lpips=lpips_val,
            ssim=ssim_val,
            perturbation_l_inf=l_inf,
        )

    def _compute_lpips(
        self,
        original: torch.Tensor,
        perturbed: torch.Tensor,
    ) -> float:
        """Compute LPIPS perceptual distance using AlexNet backbone.

        Parameters
        ----------
        original:
            Original image tensor of shape ``(C, H, W)`` in [0, 1].
        perturbed:
            Perturbed image tensor of shape ``(C, H, W)`` in [0, 1].

        Returns
        -------
        float
            LPIPS perceptual distance (>= 0).
        """
        lpips_net = self._load_lpips_net()
        with torch.no_grad():
            # LPIPS expects (B, C, H, W) in [-1, 1]
            orig_scaled = original.unsqueeze(0) * 2.0 - 1.0
            pert_scaled = perturbed.unsqueeze(0) * 2.0 - 1.0
            score = lpips_net(orig_scaled, pert_scaled)
        return float(score.squeeze().item())

    def _compute_ssim(
        self,
        original: torch.Tensor,
        perturbed: torch.Tensor,
    ) -> float:
        """Compute structural similarity index using scikit-image.

        Converts tensors to numpy arrays and computes SSIM per channel,
        then averages across channels.

        Parameters
        ----------
        original:
            Original image tensor of shape ``(C, H, W)`` in [0, 1].
        perturbed:
            Perturbed image tensor of shape ``(C, H, W)`` in [0, 1].

        Returns
        -------
        float
            SSIM value in [0, 1].
        """
        from skimage.metrics import structural_similarity  # type: ignore[import-untyped]

        orig_np = original.detach().cpu().numpy()
        pert_np = perturbed.detach().cpu().numpy()

        # Shape is (C, H, W) — compute SSIM per channel and average
        c = orig_np.shape[0]
        ssim_sum = 0.0
        for ch in range(c):
            ssim_val = structural_similarity(
                orig_np[ch],
                pert_np[ch],
                data_range=1.0,
            )
            ssim_sum += ssim_val
        return ssim_sum / c

    # ------------------------------------------------------------------
    # Resize helpers
    # ------------------------------------------------------------------

    def _downscale(
        self,
        image: torch.Tensor,
    ) -> tuple[torch.Tensor, float]:
        """Downscale an oversized image to fit within ``resize_max``.

        Preserves aspect ratio using bilinear interpolation.

        Parameters
        ----------
        image:
            Image tensor of shape ``(C, H, W)``.

        Returns
        -------
        tuple[torch.Tensor, float]
            Downscaled image and the scale factor applied.
        """
        _, h, w = image.shape
        max_dim = max(h, w)
        scale = self.config.resize_max / max_dim
        new_h = int(h * scale)
        new_w = int(w * scale)
        resized = F.interpolate(
            image.unsqueeze(0),
            size=(new_h, new_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        return resized, scale
