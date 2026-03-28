#!/usr/bin/env python3
"""Cloak CLI v2 — Effectiveness Validation Against Real AI Models.

Tests all modalities with fixed engines. Output saved to demo/v2_report.log
"""
from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

LOG_PATH = Path(__file__).resolve().parent / "v2_report.log"
logging.basicConfig(
    level=logging.INFO, format="%(message)s",
    handlers=[logging.FileHandler(LOG_PATH, mode="w"), logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("v2")

CREDS = Path(__file__).resolve().parents[2] / "api_credentials.json"
GEMMA = "google.gemma-3-27b-it"
QWEN_VL = "qwen.qwen3-vl-235b-a22b"

results = {}


def get_client():
    from tests.effectiveness.bedrock_client import BedrockClient
    return BedrockClient.from_credentials_file(CREDS)


def sbert_sim(a, b):
    from tests.effectiveness.metrics import measure_semantic_similarity
    return measure_semantic_similarity(a, b)


# ── TEXT ──────────────────────────────────────────────────────────────
log.info("=" * 70)
log.info("  CLOAK v2 EFFECTIVENESS VALIDATION")
log.info("=" * 70)

client = get_client()

log.info("\n[1/4] TEXT — Gemma 3 27B summarization + SBERT embedding")
try:
    from cloak.models import TEXT_STRENGTH_PROFILES, Strength
    from cloak.text.engine import TextEngine

    original_text = (
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars "
        "in Paris, France. It was designed by Gustave Eiffel and completed in "
        "1889 for the World's Fair. Standing at 300 metres tall, it was the "
        "tallest man-made structure until the Chrysler Building in 1930. The "
        "tower is composed of over 18000 iron pieces joined by 2.5 million "
        "rivets. It attracts nearly seven million visitors each year and remains "
        "one of the most recognisable landmarks in the world. During World War I "
        "it was used to intercept enemy radio communications. Today it is "
        "illuminated each evening by thousands of lights."
    )

    for strength in [Strength.medium, Strength.high]:
        config = TEXT_STRENGTH_PROFILES[strength]
        engine = TextEngine(config, seed=42)
        cloaked, metrics = engine.cloak(original_text)

        prompt = "Summarize in 2 sentences:\n\n{text}"
        orig_sum = client.chat(GEMMA, [{"role": "user",
            "content": prompt.format(text=original_text)}], max_tokens=200)
        cloak_sum = client.chat(GEMMA, [{"role": "user",
            "content": prompt.format(text=cloaked)}], max_tokens=200)

        sum_sim = sbert_sim(orig_sum, cloak_sum)
        emb_sim = sbert_sim(original_text, cloaked)

        log.info(f"  {strength.value:>6s}: sum_sim={sum_sim:.4f} emb_sim={emb_sim:.4f} "
                 f"edits={metrics.tokens_shifted} homoglyphs={metrics.homoglyphs_injected}")
        results[f"text_{strength.value}"] = {
            "summary_sim": sum_sim, "embed_sim": emb_sim,
            "tokens_shifted": metrics.tokens_shifted,
        }
except Exception as e:
    log.error(f"  TEXT FAILED: {e}")
    results["text_error"] = str(e)

# ── IMAGE ─────────────────────────────────────────────────────────────
log.info("\n[2/4] IMAGE — Qwen3 VL 235B description + CLIP metrics")
try:
    from PIL import Image, ImageDraw
    from cloak.image.engine import ImageEngine
    from cloak.io import load_image, save_image
    from cloak.models import IMAGE_STRENGTH_PROFILES

    img = Image.new("RGB", (256, 256), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.ellipse([60, 60, 196, 196], fill=(255, 0, 0))
    draw.rectangle([10, 10, 80, 50], fill=(0, 0, 255))
    draw.polygon([(200, 180), (160, 240), (240, 240)], fill=(0, 128, 0))
    draw.text((80, 110), "TEST", fill=(0, 0, 0))
    orig_path = Path("demo/originals/v2_image.png")
    img.save(str(orig_path))

    prompt = "Describe this image. What shapes, colors, text do you see?"
    orig_desc = client.describe_image(QWEN_VL, orig_path, prompt)
    log.info(f"  baseline desc: {orig_desc[:80]}...")

    for strength in [Strength.medium, Strength.high]:
        config = IMAGE_STRENGTH_PROFILES[strength]
        engine = ImageEngine(config)
        tensor = load_image(orig_path)
        t0 = time.monotonic()
        cloaked, m = engine.cloak(tensor)
        elapsed = time.monotonic() - t0

        cloak_path = Path(f"demo/cloaked/v2_image_{strength.value}.png")
        save_image(cloaked, cloak_path)

        cloak_desc = client.describe_image(QWEN_VL, cloak_path, prompt)
        desc_sim = sbert_sim(orig_desc, cloak_desc)

        log.info(f"  {strength.value:>6s}: desc_sim={desc_sim:.4f} clip_cos={m.clip_cosine_similarity:.4f} "
                 f"lpips={m.lpips:.4f} ssim={m.ssim:.4f} time={elapsed:.1f}s")
        results[f"image_{strength.value}"] = {
            "desc_sim": desc_sim, "clip_cos": m.clip_cosine_similarity,
            "lpips": m.lpips, "ssim": m.ssim,
        }
except Exception as e:
    log.error(f"  IMAGE FAILED: {e}")
    results["image_error"] = str(e)

# ── TABULAR ───────────────────────────────────────────────────────────
log.info("\n[3/4] TABULAR — RandomForest accuracy drop")
try:
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score
    from cloak.models import TABULAR_STRENGTH_PROFILES
    from cloak.tabular.engine import TabularEngine

    rng = np.random.default_rng(42)
    n = 500
    X = rng.standard_normal((n, 5))
    y = ((X @ np.array([0.5, -0.3, 0.4, -0.2, 0.1]) + rng.normal(0, 0.3, size=n)) > 0).astype(int)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
    df["cat"] = rng.choice(["A", "B", "C"], size=n)
    df["target"] = y

    orig_acc = cross_val_score(
        RandomForestClassifier(n_estimators=50, random_state=42), X, y, cv=5
    ).mean()
    log.info(f"  baseline accuracy: {orig_acc:.4f}")

    for strength in [Strength.medium, Strength.high]:
        config = TABULAR_STRENGTH_PROFILES[strength]
        engine = TabularEngine(config, seed=42)
        cloaked_df, m = engine.cloak(df)

        X_c = cloaked_df[[f"f{i}" for i in range(5)]].values
        cloak_acc = cross_val_score(
            RandomForestClassifier(n_estimators=50, random_state=42), X_c, y, cv=5
        ).mean()
        drop = orig_acc - cloak_acc

        orig_corr = df[[f"f{i}" for i in range(5)]].corr().values
        cloak_corr = cloaked_df[[f"f{i}" for i in range(5)]].corr().values
        frob = float(np.linalg.norm(orig_corr - cloak_corr, "fro"))

        log.info(f"  {strength.value:>6s}: acc={cloak_acc:.4f} drop={drop:.4f} "
                 f"frob={frob:.4f} swaps={m.categorical_swaps} corr_deg={m.correlation_degradation:.4f}")
        results[f"tabular_{strength.value}"] = {
            "accuracy": cloak_acc, "drop": drop, "frobenius": frob,
        }
except Exception as e:
    log.error(f"  TABULAR FAILED: {e}")
    results["tabular_error"] = str(e)

# ── AUDIO (local Whisper eval) ────────────────────────────────────────
log.info("\n[4/4] AUDIO — Local Whisper transcription WER")
try:
    import soundfile as sf
    import torch
    from cloak.audio.engine import AudioEngine
    from cloak.models import AUDIO_STRENGTH_PROFILES

    sr = 16000
    t = torch.linspace(0, 3.0, 48000)
    waveform = sum(torch.sin(2 * math.pi * f * t) for f in [100, 300, 1000, 3000]) / 4
    gen = torch.Generator().manual_seed(42)
    waveform = (waveform + torch.randn(48000, generator=gen) * 0.01).clamp(-1, 1)

    config = AUDIO_STRENGTH_PROFILES[Strength.medium]
    engine = AudioEngine(config)
    cloaked, m = engine.cloak(waveform)

    log.info(f"  medium: pesq={m.pesq:.2f} snr={m.snr_db:.1f}dB l_inf={m.perturbation_l_inf:.6f} "
             f"est_wer={m.estimated_wer_increase:.4f}")

    # Try local Whisper evaluation
    try:
        import whisper
        import imageio_ffmpeg
        os.environ["PATH"] = (
            os.path.dirname(imageio_ffmpeg.get_ffmpeg_exe())
            + ":" + os.environ.get("PATH", "")
        )
        model = whisper.load_model("tiny")
        sf.write("/tmp/orig_audio.wav", waveform.numpy(), sr)
        sf.write("/tmp/cloak_audio.wav", cloaked.numpy(), sr)
        orig_result = model.transcribe("/tmp/orig_audio.wav")
        cloak_result = model.transcribe("/tmp/cloak_audio.wav")
        log.info(f"  Whisper orig:  '{orig_result['text'][:80]}'")
        log.info(f"  Whisper cloak: '{cloak_result['text'][:80]}'")
        from tests.effectiveness.metrics import measure_wer
        wer = measure_wer(orig_result["text"], cloak_result["text"])
        log.info(f"  WER: {wer:.4f}")
        results["audio"] = {"pesq": m.pesq, "snr": m.snr_db, "wer": wer}
    except ImportError:
        log.info("  (Whisper not available for local WER eval)")
        results["audio"] = {"pesq": m.pesq, "snr": m.snr_db, "wer": "N/A"}
except Exception as e:
    log.error(f"  AUDIO FAILED: {e}")
    results["audio_error"] = str(e)

# ── FINAL REPORT ──────────────────────────────────────────────────────
log.info("\n" + "=" * 70)
log.info("  FINAL REPORT")
log.info("=" * 70)
log.info(f"\n  {'Test':<35s} {'Value':>10s} {'Target':>10s} {'Pass':>6s}")
log.info(f"  {'-'*35} {'-'*10} {'-'*10} {'-'*6}")

checks = []
for key, r in results.items():
    if "error" in key:
        continue
    if key.startswith("text_"):
        s = key.split("_")[1]
        checks.append((f"Text {s} summary sim", r["summary_sim"], "<0.70", r["summary_sim"] < 0.70))
        checks.append((f"Text {s} embed sim", r["embed_sim"], "<0.85", r["embed_sim"] < 0.85))
    elif key.startswith("image_"):
        s = key.split("_")[1]
        checks.append((f"Image {s} desc sim", r["desc_sim"], "<0.60", r["desc_sim"] < 0.60))
        checks.append((f"Image {s} CLIP cos", r["clip_cos"], "<0.80", r["clip_cos"] < 0.80))
    elif key.startswith("tabular_"):
        s = key.split("_")[1]
        checks.append((f"Tabular {s} acc drop", r["drop"], ">0.20", r["drop"] > 0.20))
    elif key == "audio" and isinstance(r.get("wer"), float):
        checks.append((f"Audio WER", r["wer"], ">0.40", r["wer"] > 0.40))

for name, val, target, passed in checks:
    v = f"{val:.4f}" if isinstance(val, float) else str(val)
    log.info(f"  {name:<35s} {v:>10s} {target:>10s} {'✓' if passed else '✗':>6s}")

pass_count = sum(1 for _, _, _, p in checks if p)
log.info(f"\n  SCORE: {pass_count}/{len(checks)} passed")
log.info(f"  API cost: ${client.total_cost_estimate:.4f}")
log.info(f"  Report: {LOG_PATH}")

Path("demo/v2_results.json").write_text(json.dumps(results, indent=2, default=str))
