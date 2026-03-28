#!/usr/bin/env python3
"""Cloak CLI Demo — Before & After Results Across All Modalities.

Generates real test assets, cloaks them, and prints detailed before/after
comparisons with quality metrics.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

# Ensure cloak package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DEMO_DIR = Path(__file__).resolve().parent
ORIG_DIR = DEMO_DIR / "originals"
CLOAK_DIR = DEMO_DIR / "cloaked"
ORIG_DIR.mkdir(exist_ok=True)
CLOAK_DIR.mkdir(exist_ok=True)


def banner(title: str) -> None:
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


# ======================================================================
# 1. TEXT CLOAKING
# ======================================================================
def demo_text() -> None:
    banner("TEXT CLOAKING (Homoglyph + Structural)")
    from cloak.models import TEXT_STRENGTH_PROFILES, Strength
    from cloak.text.engine import TextEngine

    original = (
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars "
        "in Paris, France. It was designed by Gustave Eiffel and completed in "
        "1889 for the World's Fair. Standing at 300 metres tall, it was the "
        "tallest man-made structure until the Chrysler Building in 1930. Today "
        "it attracts nearly seven million visitors each year and remains one of "
        "the most recognisable landmarks in the world."
    )

    # Save original
    orig_path = ORIG_DIR / "sample_text.md"
    orig_path.write_text(original, encoding="utf-8")

    config = TEXT_STRENGTH_PROFILES[Strength.medium]
    engine = TextEngine(config, seed=42)

    t0 = time.monotonic()
    cloaked, metrics = engine.cloak(original)
    elapsed = time.monotonic() - t0

    # Save cloaked
    cloak_path = CLOAK_DIR / "sample_text_cloaked.md"
    cloak_path.write_text(cloaked, encoding="utf-8")

    print(f"\n--- ORIGINAL (first 200 chars) ---")
    print(original[:200])
    print(f"\n--- CLOAKED (first 200 chars) ---")
    print(cloaked[:200])

    # Show character-level diff
    diffs = sum(1 for a, b in zip(original, cloaked) if a != b)
    invisible = sum(1 for c in cloaked if ord(c) in (0x200B, 0x200C, 0x200D, 0xFEFF))

    print(f"\n--- METRICS ---")
    print(f"  Homoglyphs injected:     {metrics.homoglyphs_injected}")
    print(f"  Tokens shifted:          {metrics.tokens_shifted}")
    print(f"  Zero-width chars added:  {metrics.zero_width_chars_added}")
    print(f"  SBERT similarity:        {metrics.sbert_similarity:.4f}")
    print(f"  Character-level diffs:   {diffs}")
    print(f"  Invisible chars found:   {invisible}")
    print(f"  Original length:         {len(original)}")
    print(f"  Cloaked length:          {len(cloaked)}")
    print(f"  Time:                    {elapsed:.2f}s")
    print(f"  Files: {orig_path.name} -> {cloak_path.name}")


# ======================================================================
# 2. TABULAR CLOAKING
# ======================================================================
def demo_tabular() -> None:
    banner("TABULAR CLOAKING (Gaussian Noise + Categorical Swapping)")
    import numpy as np
    import pandas as pd
    from cloak.models import TABULAR_STRENGTH_PROFILES, Strength
    from cloak.tabular.engine import TabularEngine

    # Generate a realistic dataset
    rng = np.random.default_rng(42)
    n = 500
    df = pd.DataFrame({
        "age": rng.integers(18, 80, size=n).astype(float),
        "income": rng.normal(50000, 15000, size=n).round(2),
        "score": rng.uniform(0, 100, size=n).round(2),
        "city": rng.choice(["New York", "London", "Tokyo", "Berlin", "Paris"], size=n),
        "category": rng.choice(["A", "B", "C", "D"], size=n),
    })

    orig_path = ORIG_DIR / "sample_data.csv"
    df.to_csv(orig_path, index=False)

    config = TABULAR_STRENGTH_PROFILES[Strength.medium]
    engine = TabularEngine(config, seed=42)

    t0 = time.monotonic()
    cloaked_df, metrics = engine.cloak(df)
    elapsed = time.monotonic() - t0

    cloak_path = CLOAK_DIR / "sample_data_cloaked.csv"
    cloaked_df.to_csv(cloak_path, index=False)

    num_cols = ["age", "income", "score"]
    print(f"\n--- ORIGINAL STATS ---")
    print(df[num_cols].describe().round(2).to_string())

    print(f"\n--- CLOAKED STATS ---")
    print(cloaked_df[num_cols].describe().round(2).to_string())

    print(f"\n--- ORIGINAL CORRELATION ---")
    print(df[num_cols].corr().round(4).to_string())

    print(f"\n--- CLOAKED CORRELATION ---")
    print(cloaked_df[num_cols].corr().round(4).to_string())

    # Correlation degradation
    orig_corr = df[num_cols].corr().values
    cloak_corr = cloaked_df[num_cols].corr().values
    frob = np.linalg.norm(orig_corr - cloak_corr, "fro")

    print(f"\n--- METRICS ---")
    for col, dev in metrics.mean_deviation.items():
        print(f"  Mean deviation ({col}):  {dev:.4f}")
    print(f"  Correlation degradation: {metrics.correlation_degradation:.4f}")
    print(f"  Frobenius norm diff:     {frob:.4f}")
    print(f"  Values out of range:     {metrics.values_out_of_range}")
    print(f"  Categorical swaps:       {metrics.categorical_swaps}")
    print(f"  Shape preserved:         {df.shape} -> {cloaked_df.shape}")
    print(f"  Time:                    {elapsed:.2f}s")
    print(f"  Files: {orig_path.name} -> {cloak_path.name}")


# ======================================================================
# 3. IMAGE CLOAKING
# ======================================================================
def demo_image() -> None:
    banner("IMAGE CLOAKING (PGD against OpenCLIP + LPIPS)")
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    # Generate a real 512x512 image with recognizable content
    img = Image.new("RGB", (512, 512), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Red circle
    draw.ellipse([150, 150, 350, 350], fill=(255, 0, 0))
    # Blue rectangle
    draw.rectangle([20, 20, 180, 120], fill=(0, 0, 255))
    # Green triangle
    draw.polygon([(400, 350), (330, 490), (470, 490)], fill=(0, 128, 0))
    # Text
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 36)
    except OSError:
        font = ImageFont.load_default()
    draw.text((160, 230), "CLOAK", fill=(0, 0, 0), font=font)

    orig_path = ORIG_DIR / "sample_image.png"
    img.save(str(orig_path))
    print(f"\n  Generated {orig_path.name}: {img.size[0]}x{img.size[1]} RGB")

    try:
        from cloak.image.engine import ImageEngine
        from cloak.io import load_image, save_image
        from cloak.models import IMAGE_STRENGTH_PROFILES, Strength

        config = IMAGE_STRENGTH_PROFILES[Strength.medium]
        engine = ImageEngine(config)

        image_tensor = load_image(orig_path)
        print(f"  Input tensor shape: {tuple(image_tensor.shape)}, dtype: {image_tensor.dtype}")

        t0 = time.monotonic()
        cloaked_tensor, metrics = engine.cloak(image_tensor)
        elapsed = time.monotonic() - t0

        cloak_path = CLOAK_DIR / "sample_image_cloaked.png"
        save_image(cloaked_tensor, cloak_path)

        print(f"\n--- METRICS ---")
        print(f"  CLIP cosine similarity:  {metrics.clip_cosine_similarity:.4f}")
        print(f"  LPIPS:                   {metrics.lpips:.4f}")
        print(f"  SSIM:                    {metrics.ssim:.4f}")
        print(f"  Perturbation L-inf:      {metrics.perturbation_l_inf:.6f}")
        print(f"  Epsilon budget:          {config.epsilon:.6f}")
        print(f"  Shape preserved:         {tuple(image_tensor.shape)} -> {tuple(cloaked_tensor.shape)}")
        print(f"  Time:                    {elapsed:.2f}s")
        print(f"  Files: {orig_path.name} -> {cloak_path.name}")

        # Pixel-level comparison
        import torch
        diff = (cloaked_tensor - image_tensor).abs()
        print(f"  Max pixel diff:          {diff.max().item():.6f}")
        print(f"  Mean pixel diff:         {diff.mean().item():.6f}")

    except Exception as exc:
        print(f"\n  [SKIP] Image cloaking failed: {exc}")
        print(f"  (This requires open-clip-torch and lpips model downloads)")


# ======================================================================
# 4. AUDIO CLOAKING
# ======================================================================
def demo_audio() -> None:
    banner("AUDIO CLOAKING (PGD against Whisper + Psychoacoustic Masking)")
    import math
    import numpy as np
    import soundfile as sf
    import torch

    # Generate a 3-second audio with speech-like characteristics
    sr = 16000
    duration = 3.0
    n_samples = int(sr * duration)
    t = torch.linspace(0, duration, n_samples)

    # Composite sine waves at speech frequencies
    waveform = torch.zeros(n_samples)
    for f in [100.0, 300.0, 1000.0, 3000.0]:
        waveform += torch.sin(2 * math.pi * f * t)
    waveform /= 4.0
    gen = torch.Generator().manual_seed(42)
    waveform += torch.randn(n_samples, generator=gen) * 0.01
    waveform = waveform.clamp(-1.0, 1.0)

    orig_path = ORIG_DIR / "sample_audio.wav"
    sf.write(str(orig_path), waveform.numpy(), sr)
    print(f"\n  Generated {orig_path.name}: {duration}s, {sr}Hz, {n_samples} samples")

    try:
        from cloak.audio.engine import AudioEngine
        from cloak.models import AUDIO_STRENGTH_PROFILES, Strength

        config = AUDIO_STRENGTH_PROFILES[Strength.medium]
        engine = AudioEngine(config)

        t0 = time.monotonic()
        cloaked, metrics = engine.cloak(waveform)
        elapsed = time.monotonic() - t0

        cloak_path = CLOAK_DIR / "sample_audio_cloaked.wav"
        sf.write(str(cloak_path), cloaked.numpy(), sr)

        print(f"\n--- METRICS ---")
        print(f"  PESQ:                    {metrics.pesq:.4f}")
        print(f"  SNR (dB):                {metrics.snr_db:.2f}")
        print(f"  Perturbation L-inf:      {metrics.perturbation_l_inf:.6f}")
        print(f"  Est. WER increase:       {metrics.estimated_wer_increase:.4f}")
        print(f"  Shape preserved:         {waveform.shape} -> {cloaked.shape}")
        print(f"  Time:                    {elapsed:.2f}s")
        print(f"  Files: {orig_path.name} -> {cloak_path.name}")

        diff = (cloaked - waveform).abs()
        print(f"  Max sample diff:         {diff.max().item():.6f}")
        print(f"  Mean sample diff:        {diff.mean().item():.6f}")

    except Exception as exc:
        print(f"\n  [SKIP] Audio cloaking failed: {exc}")
        print(f"  (This requires openai-whisper model download)")


# ======================================================================
# 5. VIDEO CLOAKING
# ======================================================================
def demo_video() -> None:
    banner("VIDEO CLOAKING (Per-frame PGD + Temporal Warm-start)")
    import cv2
    import numpy as np

    # Generate a 1-second 256x256 video at 10fps (small for demo speed)
    width, height, fps, duration = 256, 256, 10, 1.0
    n_frames = int(fps * duration)

    orig_path = ORIG_DIR / "sample_video.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(orig_path), fourcc, fps, (width, height))
    for i in range(n_frames):
        t = i / max(n_frames - 1, 1)
        x = np.linspace(0, 1, width, dtype=np.float32)
        y = np.linspace(0, 1, height, dtype=np.float32)
        xv, yv = np.meshgrid(x, y)
        r = np.clip((xv + t) % 1.0 * 255, 0, 255).astype(np.uint8)
        g = np.clip((yv + t * 0.5) % 1.0 * 255, 0, 255).astype(np.uint8)
        b = np.clip(((1 - xv) + t * 0.3) % 1.0 * 255, 0, 255).astype(np.uint8)
        frame = np.stack([b, g, r], axis=-1)
        writer.write(frame)
    writer.release()
    print(f"\n  Generated {orig_path.name}: {n_frames} frames, {fps}fps, {width}x{height}")

    try:
        from cloak.video.engine import VideoEngine
        from cloak.models import VIDEO_STRENGTH_PROFILES, ImageConfig, VideoConfig, Strength

        # Use a lightweight config for demo (fewer PGD iterations)
        from cloak.models import IMAGE_STRENGTH_PROFILES
        base_img = IMAGE_STRENGTH_PROFILES[Strength.medium]
        fast_img_config = ImageConfig(
            epsilon=base_img.epsilon,
            pgd_iterations=3,  # reduced for demo speed
            pgd_alpha=base_img.pgd_alpha,
            clip_model=base_img.clip_model,
            clip_pretrained=base_img.clip_pretrained,
            max_lpips=base_img.max_lpips,
            min_ssim=base_img.min_ssim,
            lpips_lambda=base_img.lpips_lambda,
            resize_max=base_img.resize_max,
        )
        fast_config = VideoConfig(
            image_config=fast_img_config,
            audio_config=None,  # skip audio for demo speed
            temporal_warmstart=True,
            max_frames=None,
            frame_skip=1,
        )
        engine = VideoEngine(fast_config)

        t0 = time.monotonic()
        output_path, metrics = engine.cloak(orig_path)
        elapsed = time.monotonic() - t0

        # Move to cloaked dir
        cloak_path = CLOAK_DIR / "sample_video_cloaked.mp4"
        if output_path != cloak_path:
            output_path.replace(cloak_path)

        print(f"\n--- METRICS ---")
        print(f"  Total frames:            {metrics.total_frames}")
        print(f"  Processed frames:        {metrics.processed_frames}")
        print(f"  Mean CLIP cosine sim:    {metrics.mean_clip_cosine_similarity:.4f}")
        print(f"  Mean LPIPS:              {metrics.mean_lpips:.4f}")
        print(f"  Mean SSIM:               {metrics.mean_ssim:.4f}")
        print(f"  Min SSIM (worst frame):  {metrics.min_ssim:.4f}")
        print(f"  Max LPIPS (worst frame): {metrics.max_lpips:.4f}")
        print(f"  Audio cloaked:           {metrics.audio_metrics is not None}")
        print(f"  Time:                    {elapsed:.2f}s")
        print(f"  Files: {orig_path.name} -> {cloak_path.name}")

    except Exception as exc:
        print(f"\n  [SKIP] Video cloaking failed: {exc}")
        print(f"  (This requires open-clip-torch, lpips, and opencv-python)")


# ======================================================================
# MAIN
# ======================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("  CLOAK CLI — REAL MODALITY DEMO")
    print("  Before & After Results Across All Modalities")
    print("=" * 70)

    demo_text()
    demo_tabular()
    demo_image()
    demo_audio()
    demo_video()

    banner("DEMO COMPLETE")
    print(f"\n  Original files: {ORIG_DIR}")
    print(f"  Cloaked files:  {CLOAK_DIR}")
    print(f"\n  Open the files to compare visually!")
    print()
