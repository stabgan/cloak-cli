"""Audio cloaking engine — PGD adversarial perturbation against Whisper.

Orchestrates the full audio cloaking pipeline: psychoacoustic masking,
PGD optimization against a quantized Whisper encoder, quality validation,
and automatic retry with reduced epsilon.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
import torch

from cloak.audio.masker import compute_psychoacoustic_mask
from cloak.exceptions import ModelNotAvailableError, QualityBelowThresholdError
from cloak.models import AudioConfig, AudioMetrics

if TYPE_CHECKING:
    pass


class AudioEngine:
    """PGD-based adversarial audio cloaking engine."""

    def __init__(self, config: AudioConfig) -> None:
        self.config = config
        self._encoder: torch.nn.Module | None = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def cloak(
        self, waveform: torch.Tensor,
    ) -> tuple[torch.Tensor, AudioMetrics]:
        """Apply PGD adversarial perturbation to audio waveform.

        Includes quality retry logic: if PESQ/SNR below threshold,
        reduce epsilon by 50% and retry up to 3 times.
        """
        waveform = waveform.to(self._device)
        original = waveform.detach().clone()

        # Handle long audio via chunking
        chunk_threshold = int(30.0 * self.config.sample_rate)
        if waveform.shape[0] > chunk_threshold:
            perturbed = self._process_chunked(waveform, chunk_seconds=30.0)
        else:
            perturbed = self._run_with_retries(original)

        metrics = self._validate_quality(original, perturbed)
        return perturbed.cpu(), metrics

    def _run_with_retries(self, waveform: torch.Tensor) -> torch.Tensor:
        """Run PGD with quality-based retry logic."""
        epsilon = self.config.epsilon
        best_perturbed: torch.Tensor | None = None
        best_snr = -float("inf")

        max_retries = 3
        for attempt in range(max_retries + 1):
            mask = compute_psychoacoustic_mask(
                waveform.cpu(), self.config.sample_rate,
            )
            perturbed = self._pgd_attack(waveform, mask, epsilon)
            metrics = self._validate_quality(waveform, perturbed)

            if metrics.snr_db > best_snr:
                best_snr = metrics.snr_db
                best_perturbed = perturbed.detach().clone()

            if metrics.pesq >= self.config.min_pesq and metrics.snr_db >= self.config.min_snr_db:
                return perturbed

            if attempt < max_retries:
                epsilon *= 0.5  # reduce epsilon by 50%

        # Return best result with warning
        warnings.warn(
            f"Audio quality below threshold after {max_retries} retries. "
            f"Best SNR: {best_snr:.1f} dB. Returning best result.",
            stacklevel=2,
        )
        assert best_perturbed is not None
        return best_perturbed

    # ------------------------------------------------------------------
    # Whisper encoder
    # ------------------------------------------------------------------

    def _load_whisper_encoder(self) -> torch.nn.Module:
        """Load quantized Whisper encoder model."""
        if self._encoder is not None:
            return self._encoder

        try:
            import whisper  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ModelNotAvailableError(
                "Whisper is not installed. Install with: pip install openai-whisper"
            ) from exc

        model = whisper.load_model(self.config.whisper_model, device=self._device)
        encoder = model.encoder
        encoder.eval()
        for param in encoder.parameters():
            param.requires_grad_(False)

        self._encoder = encoder
        return encoder

    # ------------------------------------------------------------------
    # PGD attack
    # ------------------------------------------------------------------

    def _pgd_attack(
        self,
        waveform: torch.Tensor,
        mask: np.ndarray,
        epsilon: float | None = None,
    ) -> torch.Tensor:
        """Run PGD optimization loop.

        Key invariants:
        - delta always projected to epsilon-ball
        - (waveform + delta) always clamped to [-1, 1]
        - Gradient computed fresh each iteration
        """
        if epsilon is None:
            epsilon = self.config.epsilon

        encoder = self._load_whisper_encoder()
        alpha = self.config.pgd_alpha
        iterations = self.config.pgd_iterations

        mask_tensor = torch.from_numpy(mask).float().to(self._device)

        # Compute original embedding (detached)
        with torch.no_grad():
            orig_input = self._prepare_whisper_input(waveform)
            original_embedding = encoder(orig_input).detach()

        # Initialize delta with small random noise
        delta = torch.zeros_like(waveform, requires_grad=True)
        delta.data.uniform_(-epsilon * 0.1, epsilon * 0.1)

        for _i in range(iterations):
            # Compute perturbed waveform
            perturbed = torch.clamp(waveform + delta, -1.0, 1.0)

            # Forward pass through Whisper encoder
            whisper_input = self._prepare_whisper_input(perturbed)
            embedding = encoder(whisper_input)

            # Maximize embedding distance (untargeted attack)
            loss = -torch.nn.functional.cosine_similarity(
                embedding.flatten().unsqueeze(0),
                original_embedding.flatten().unsqueeze(0),
                dim=1,
            ).mean()

            loss.backward()

            # FGSM step with psychoacoustic mask
            # mask: 0.0 = masked (safe to perturb), 1.0 = audible (suppress)
            with torch.no_grad():
                grad_sign = delta.grad.sign()
                effective_alpha = alpha * (1.0 - mask_tensor)
                delta.data = delta.data - effective_alpha * grad_sign

                # Project back to epsilon-ball
                delta.data = torch.clamp(delta.data, -epsilon, epsilon)

                # Ensure valid waveform range
                delta.data = torch.clamp(waveform + delta.data, -1.0, 1.0) - waveform

            delta.grad.zero_()

        return (waveform + delta.detach()).clamp(-1.0, 1.0)

    def _prepare_whisper_input(self, waveform: torch.Tensor) -> torch.Tensor:
        """Prepare waveform for Whisper encoder input.

        Whisper expects log-mel spectrogram of shape (batch, 80, 3000).
        """
        try:
            import whisper  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ModelNotAvailableError(
                "Whisper is not installed. Install with: pip install openai-whisper"
            ) from exc

        # Pad or trim to 30 seconds (Whisper's expected input length)
        audio = whisper.pad_or_trim(waveform)
        mel = whisper.log_mel_spectrogram(audio).to(self._device)
        if mel.dim() == 2:
            mel = mel.unsqueeze(0)  # add batch dimension
        return mel

    # ------------------------------------------------------------------
    # Quality validation
    # ------------------------------------------------------------------

    def _validate_quality(
        self, original: torch.Tensor, perturbed: torch.Tensor,
    ) -> AudioMetrics:
        """Compute PESQ, SNR, L-inf, estimated WER increase."""
        orig_np = original.detach().cpu().numpy().astype(np.float64)
        pert_np = perturbed.detach().cpu().numpy().astype(np.float64)

        noise = pert_np - orig_np

        # L-inf
        l_inf = float(np.max(np.abs(noise)))

        # SNR
        signal_power = float(np.mean(orig_np ** 2))
        noise_power = float(np.mean(noise ** 2))
        if noise_power < 1e-20:
            snr_db = 100.0
        else:
            snr_db = 10.0 * np.log10(signal_power / (noise_power + 1e-20))

        # PESQ — try real library, fall back to SNR-based estimate
        pesq_score = self._compute_pesq(orig_np, pert_np)

        # Estimated WER increase — heuristic based on perturbation magnitude
        # Higher L-inf relative to epsilon → more disruption
        wer_estimate = min(1.0, l_inf / (self.config.epsilon + 1e-10) * 0.5)

        return AudioMetrics(
            pesq=pesq_score,
            snr_db=snr_db,
            perturbation_l_inf=l_inf,
            estimated_wer_increase=wer_estimate,
        )

    # ------------------------------------------------------------------
    # Chunked processing for large files
    # ------------------------------------------------------------------

    def _process_chunked(
        self, waveform: torch.Tensor, chunk_seconds: float = 30.0,
    ) -> torch.Tensor:
        """Process long audio in overlapping chunks with crossfade."""
        chunk_size = int(chunk_seconds * self.config.sample_rate)
        overlap = int(2.0 * self.config.sample_rate)  # 2 second overlap
        total_len = waveform.shape[0]

        output = torch.zeros_like(waveform)
        weight = torch.zeros(total_len, device=waveform.device)

        start = 0
        while start < total_len:
            end = min(start + chunk_size, total_len)
            chunk = waveform[start:end]

            perturbed_chunk = self._run_with_retries(chunk)

            # Build crossfade window
            chunk_len = end - start
            win = torch.ones(chunk_len, device=waveform.device)
            if start > 0 and overlap > 0:
                fade_len = min(overlap, chunk_len)
                win[:fade_len] = torch.linspace(0.0, 1.0, fade_len, device=waveform.device)
            if end < total_len and overlap > 0:
                fade_len = min(overlap, chunk_len)
                win[-fade_len:] = torch.linspace(1.0, 0.0, fade_len, device=waveform.device)

            output[start:end] += perturbed_chunk * win
            weight[start:end] += win

            # Advance by chunk_size minus overlap
            start += chunk_size - overlap
            if start + overlap >= total_len and end >= total_len:
                break

        # Normalize by accumulated weight
        safe_weight = torch.clamp(weight, min=1e-8)
        output = output / safe_weight
        output = torch.clamp(output, -1.0, 1.0)

        return output

    def _compute_pesq(self, original: np.ndarray, perturbed: np.ndarray) -> float:
        """Compute PESQ score, falling back to SNR-based estimate."""
        try:
            from pesq import pesq  # type: ignore[import-untyped]

            score = pesq(self.config.sample_rate, original, perturbed, "wb")
            return float(score)
        except Exception:
            # Fall back to SNR-based estimate
            noise = perturbed - original
            noise_power = float(np.mean(noise ** 2))
            signal_power = float(np.mean(original ** 2))
            if noise_power < 1e-20:
                return 4.5
            snr = 10.0 * np.log10(signal_power / (noise_power + 1e-20))
            # Map SNR to approximate PESQ: SNR 35dB → ~3.5, SNR 45dB → ~4.0
            return float(np.clip(2.0 + snr / 20.0, 1.0, 4.5))
