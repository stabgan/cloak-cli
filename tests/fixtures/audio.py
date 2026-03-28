"""Generate deterministic test audio for effectiveness testing."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


def generate_test_audio(
    path: Path,
    duration: float = 3.0,
    sample_rate: int = 16000,
) -> Path:
    """Create a WAV file with composite sine waves and Gaussian noise.

    The waveform is a sum of sine waves at 100 Hz, 300 Hz, 1000 Hz, and
    3000 Hz, plus low-level Gaussian noise.  A fixed seed is used so the
    output is deterministic.

    Parameters
    ----------
    path : Path
        Output file path for the WAV.
    duration : float
        Duration in seconds (default 3.0).
    sample_rate : int
        Sample rate in Hz (default 16000).

    Returns
    -------
    Path
        The written file path.
    """
    path = Path(path)
    n_samples = int(duration * sample_rate)

    # Deterministic RNG
    gen = torch.Generator().manual_seed(42)

    t = torch.linspace(0, duration, n_samples)

    # Composite sine waves
    freqs = [100.0, 300.0, 1000.0, 3000.0]
    waveform = torch.zeros(n_samples)
    for f in freqs:
        waveform += torch.sin(2 * math.pi * f * t)
    waveform /= len(freqs)  # normalise amplitude

    # Add Gaussian noise
    noise = torch.randn(n_samples, generator=gen) * 0.01
    waveform = waveform + noise

    # Clip to [-1, 1]
    waveform = torch.clamp(waveform, -1.0, 1.0)

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), waveform.numpy(), sample_rate)
    return path
