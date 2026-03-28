"""Psychoacoustic masking for audio adversarial perturbation.

Computes a time-domain mask indicating where perturbations are
perceptually inaudible due to simultaneous and temporal masking.
"""

from __future__ import annotations

import numpy as np
import torch


def _hz_to_bark(hz: float) -> float:
    """Convert frequency in Hz to Bark scale."""
    return 13.0 * np.arctan(0.00076 * hz) + 3.5 * np.arctan((hz / 7500.0) ** 2)


def _find_spectral_peaks(spectrum: np.ndarray) -> list[tuple[int, float]]:
    """Find local maxima (tonal maskers) in a power spectrum.

    Returns list of (bin_index, power_dB) for each peak.
    """
    peaks: list[tuple[int, float]] = []
    if len(spectrum) < 3:
        return peaks
    for i in range(1, len(spectrum) - 1):
        if spectrum[i] > spectrum[i - 1] and spectrum[i] > spectrum[i + 1]:
            peaks.append((i, float(spectrum[i])))
    return peaks


def compute_psychoacoustic_mask(
    waveform: torch.Tensor,
    sample_rate: int = 16000,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """Compute psychoacoustic masking threshold for the waveform.

    Uses STFT to identify frequency bands where perturbations are
    inaudible due to simultaneous masking.

    Returns mask array with same length as waveform.
    Values in [0.0, 1.0] where 0.0 = fully masked (safe to perturb),
    1.0 = fully audible (suppress perturbation).
    """
    waveform_len = waveform.shape[0]

    # Step 1: STFT to get frequency representation
    window = torch.hann_window(n_fft, device=waveform.device)
    stft = torch.stft(
        waveform, n_fft=n_fft, hop_length=hop_length,
        window=window, return_complex=True,
    )
    magnitude = torch.abs(stft)  # (n_freq, n_frames)
    power_db = 20.0 * torch.log10(magnitude + 1e-10)
    power_db_np = power_db.detach().cpu().numpy()

    n_freq, n_frames = power_db_np.shape

    # Precompute Bark values for each frequency bin
    freq_hz = np.arange(n_freq) * (sample_rate / n_fft)
    bark_values = np.array([_hz_to_bark(f) for f in freq_hz])

    # Step 2: For each frame, compute masking threshold per frequency bin
    mask_threshold = np.full_like(power_db_np, -100.0)

    for frame in range(n_frames):
        spectrum = power_db_np[:, frame]
        peaks = _find_spectral_peaks(spectrum)

        for peak_bin, peak_power in peaks:
            peak_bark = bark_values[peak_bin]
            # Spreading function: masking decreases with Bark distance
            bark_dist = np.abs(bark_values - peak_bark)
            # Masking power decays at ~6 dB per Bark
            spreading = peak_power - 6.0 * bark_dist
            # Only apply within 3 Bark
            valid = bark_dist < 3.0
            mask_threshold[:, frame] = np.where(
                valid,
                np.maximum(mask_threshold[:, frame], spreading),
                mask_threshold[:, frame],
            )

    # Step 3: Compute audibility — sigmoid of (power - threshold)
    audibility = 1.0 / (1.0 + np.exp(-(power_db_np - mask_threshold) / 5.0))

    # Step 4: Convert frequency-domain mask to time-domain
    # Average across frequency bins per frame to get per-frame audibility
    frame_audibility = np.mean(audibility, axis=0)  # (n_frames,)

    # Interpolate frame-level mask to sample-level
    frame_centers = np.arange(n_frames) * hop_length + n_fft // 2
    frame_centers = np.clip(frame_centers, 0, waveform_len - 1)

    sample_indices = np.arange(waveform_len)
    time_mask = np.interp(sample_indices, frame_centers, frame_audibility)

    # Step 5: Smooth with Gaussian kernel to avoid sharp transitions
    kernel_size = max(hop_length // 2, 1)
    kernel = np.exp(-0.5 * (np.arange(-kernel_size, kernel_size + 1) / (kernel_size / 3.0)) ** 2)
    kernel = kernel / kernel.sum()
    time_mask = np.convolve(time_mask, kernel, mode="same")

    # Step 6: Clamp to [0.0, 1.0]
    time_mask = np.clip(time_mask, 0.0, 1.0)

    return time_mask
