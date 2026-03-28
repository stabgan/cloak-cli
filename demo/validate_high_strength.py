#!/usr/bin/env python3
"""Cloak CLI — HIGH STRENGTH Effectiveness Validation.

Compares LOW vs MEDIUM vs HIGH strength across all modalities to show
the effectiveness-quality tradeoff. Sends to real AI models via Bedrock.

Output: demo/high_strength_report.log
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

LOG_PATH = Path(__file__).resolve().parent / "high_strength_report.log"
logging.basicConfig(
    level=logging.INFO, format="%(message)s",
    handlers=[logging.FileHandler(LOG_PATH, mode="w"), logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("validate")

CREDS_PATH = Path(__file__).resolve().parents[2] / "api_credentials.json"
GEMMA = "google.gemma-3-27b-it"
QWEN_VL = "qwen.qwen3-vl-235b-a22b"


def get_client():
    from tests.effectiveness.bedrock_client import BedrockClient
    return BedrockClient.from_credentials_file(CREDS_PATH)


def measure_sbert(a: str, b: str) -> float:
    from tests.effectiveness.metrics import measure_semantic_similarity
    return measure_semantic_similarity(a, b)


# ==================================================================
# TEXT: Compare all 3 strengths
# ==================================================================
def validate_text_all_strengths(client) -> dict:
    log.info("\n" + "=" * 70)
    log.info("  TEXT CLOAKING — All Strengths vs Gemma 3 27B")
    log.info("=" * 70)

    from cloak.models import TEXT_STRENGTH_PROFILES, Strength
    from cloak.text.engine import TextEngine

    original = (
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars "
        "in Paris, France. It was designed by Gustave Eiffel and completed in "
        "1889 for the World's Fair. Standing at 300 metres tall, it was the "
        "tallest man-made structure until the Chrysler Building in 1930. The "
        "tower is composed of over 18000 iron pieces joined by 2.5 million "
        "rivets. It attracts nearly seven million visitors each year."
    )

    prompt = "Summarize in 2 sentences:\n\n{text}"
    log.info("  Getting baseline summary...")
    orig_summary = client.chat(GEMMA, [{"role": "user",
        "content": prompt.format(text=original)}], max_tokens=200)
    log.info(f"  Baseline: {orig_summary[:100]}...")

    results = {}
    for strength in [Strength.low, Strength.medium, Strength.high]:
        config = TEXT_STRENGTH_PROFILES[strength]
        engine = TextEngine(config, seed=42)
        cloaked, metrics = engine.cloak(original)

        cloak_summary = client.chat(GEMMA, [{"role": "user",
            "content": prompt.format(text=cloaked)}], max_tokens=200)

        summary_sim = measure_sbert(orig_summary, cloak_summary)
        embed_sim = measure_sbert(original, cloaked)

        results[strength.value] = {
            "summary_sim": summary_sim,
            "embed_sim": embed_sim,
            "homoglyphs": metrics.homoglyphs_injected,
            "zw_chars": metrics.zero_width_chars_added,
        }
        log.info(f"  {strength.value:>6s}: summary_sim={summary_sim:.4f}, "
                 f"embed_sim={embed_sim:.4f}, "
                 f"homoglyphs={metrics.homoglyphs_injected}, "
                 f"zw_chars={metrics.zero_width_chars_added}")

    return results


# ==================================================================
# IMAGE: Compare all 3 strengths
# ==================================================================
def validate_image_all_strengths(client) -> dict:
    log.info("\n" + "=" * 70)
    log.info("  IMAGE CLOAKING — All Strengths vs Qwen3 VL 235B")
    log.info("=" * 70)

    from PIL import Image, ImageDraw
    from cloak.image.engine import ImageEngine
    from cloak.io import load_image, save_image
    from cloak.models import IMAGE_STRENGTH_PROFILES, Strength

    img = Image.new("RGB", (256, 256), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.ellipse([60, 60, 196, 196], fill=(255, 0, 0))
    draw.rectangle([10, 10, 80, 50], fill=(0, 0, 255))
    draw.polygon([(200, 180), (160, 240), (240, 240)], fill=(0, 128, 0))
    draw.text((80, 110), "TEST", fill=(0, 0, 0))
    orig_path = Path("demo/originals/val_image.png")
    img.save(str(orig_path))

    prompt = "Describe this image. What shapes, colors, text do you see?"
    log.info("  Getting baseline description...")
    orig_desc = client.describe_image(QWEN_VL, orig_path, prompt)
    log.info(f"  Baseline: {orig_desc[:100]}...")

    results = {}
    for strength in [Strength.low, Strength.medium, Strength.high]:
        config = IMAGE_STRENGTH_PROFILES[strength]
        engine = ImageEngine(config)
        tensor = load_image(orig_path)

        log.info(f"  {strength.value}: PGD eps={config.epsilon:.4f}, "
                 f"iters={config.pgd_iterations}...")
        t0 = time.monotonic()
        cloaked, m = engine.cloak(tensor)
        elapsed = time.monotonic() - t0

        cloak_path = Path(f"demo/cloaked/val_image_{strength.value}.png")
        save_image(cloaked, cloak_path)

        cloak_desc = client.describe_image(QWEN_VL, cloak_path, prompt)
        desc_sim = measure_sbert(orig_desc, cloak_desc)

        results[strength.value] = {
            "desc_sim": desc_sim,
            "clip_cos": m.clip_cosine_similarity,
            "lpips": m.lpips,
            "ssim": m.ssim,
            "l_inf": m.perturbation_l_inf,
            "time": elapsed,
        }
        log.info(f"  {strength.value:>6s}: desc_sim={desc_sim:.4f}, "
                 f"clip_cos={m.clip_cosine_similarity:.4f}, "
                 f"lpips={m.lpips:.4f}, ssim={m.ssim:.4f}, "
                 f"time={elapsed:.1f}s")

    return results


# ==================================================================
# TABULAR: Compare all 3 strengths
# ==================================================================
def validate_tabular_all_strengths() -> dict:
    log.info("\n" + "=" * 70)
    log.info("  TABULAR CLOAKING — All Strengths vs RandomForest")
    log.info("=" * 70)

    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score
    from cloak.models import TABULAR_STRENGTH_PROFILES, Strength
    from cloak.tabular.engine import TabularEngine

    rng = np.random.default_rng(42)
    n = 500
    X = rng.standard_normal((n, 5))
    weights = np.array([0.5, -0.3, 0.4, -0.2, 0.1])
    y = ((X @ weights + rng.normal(0, 0.3, size=n)) > 0).astype(int)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
    df["cat"] = rng.choice(["A", "B", "C"], size=n)
    df["target"] = y

    orig_acc = cross_val_score(
        RandomForestClassifier(n_estimators=50, random_state=42),
        X, y, cv=5, scoring="accuracy"
    ).mean()
    log.info(f"  Baseline accuracy: {orig_acc:.4f}")

    results = {}
    for strength in [Strength.low, Strength.medium, Strength.high]:
        config = TABULAR_STRENGTH_PROFILES[strength]
        engine = TabularEngine(config, seed=42)
        cloaked_df, m = engine.cloak(df)

        X_c = cloaked_df[[f"f{i}" for i in range(5)]].values
        cloak_acc = cross_val_score(
            RandomForestClassifier(n_estimators=50, random_state=42),
            X_c, y, cv=5, scoring="accuracy"
        ).mean()
        drop = orig_acc - cloak_acc

        orig_corr = df[[f"f{i}" for i in range(5)]].corr().values
        cloak_corr = cloaked_df[[f"f{i}" for i in range(5)]].corr().values
        frob = float(np.linalg.norm(orig_corr - cloak_corr, "fro"))

        results[strength.value] = {
            "accuracy": cloak_acc, "drop": drop,
            "frobenius": frob, "swaps": m.categorical_swaps,
        }
        log.info(f"  {strength.value:>6s}: acc={cloak_acc:.4f}, "
                 f"drop={drop:.4f}, frob={frob:.4f}, swaps={m.categorical_swaps}")

    return results


# ==================================================================
# FINAL REPORT
# ==================================================================
def print_final(text_r, image_r, tab_r):
    log.info("\n" + "=" * 70)
    log.info("  COMPREHENSIVE EFFECTIVENESS REPORT")
    log.info("=" * 70)

    log.info(f"\n  {'':15s} {'LOW':>12s} {'MEDIUM':>12s} {'HIGH':>12s}")
    log.info(f"  {'-'*15} {'-'*12} {'-'*12} {'-'*12}")

    if text_r:
        for k in ["low", "medium", "high"]:
            r = text_r.get(k, {})
        log.info(f"  {'Text summ sim':<15s} "
                 f"{text_r.get('low',{}).get('summary_sim',0):.4f}       "
                 f"{text_r.get('medium',{}).get('summary_sim',0):.4f}       "
                 f"{text_r.get('high',{}).get('summary_sim',0):.4f}")
        log.info(f"  {'Text embed sim':<15s} "
                 f"{text_r.get('low',{}).get('embed_sim',0):.4f}       "
                 f"{text_r.get('medium',{}).get('embed_sim',0):.4f}       "
                 f"{text_r.get('high',{}).get('embed_sim',0):.4f}")

    if image_r:
        log.info(f"  {'Img desc sim':<15s} "
                 f"{image_r.get('low',{}).get('desc_sim',0):.4f}       "
                 f"{image_r.get('medium',{}).get('desc_sim',0):.4f}       "
                 f"{image_r.get('high',{}).get('desc_sim',0):.4f}")
        log.info(f"  {'Img CLIP cos':<15s} "
                 f"{image_r.get('low',{}).get('clip_cos',0):.4f}       "
                 f"{image_r.get('medium',{}).get('clip_cos',0):.4f}       "
                 f"{image_r.get('high',{}).get('clip_cos',0):.4f}")
        log.info(f"  {'Img SSIM':<15s} "
                 f"{image_r.get('low',{}).get('ssim',0):.4f}       "
                 f"{image_r.get('medium',{}).get('ssim',0):.4f}       "
                 f"{image_r.get('high',{}).get('ssim',0):.4f}")

    if tab_r:
        log.info(f"  {'Tab acc drop':<15s} "
                 f"{tab_r.get('low',{}).get('drop',0):.4f}       "
                 f"{tab_r.get('medium',{}).get('drop',0):.4f}       "
                 f"{tab_r.get('high',{}).get('drop',0):.4f}")
        log.info(f"  {'Tab corr frob':<15s} "
                 f"{tab_r.get('low',{}).get('frobenius',0):.4f}       "
                 f"{tab_r.get('medium',{}).get('frobenius',0):.4f}       "
                 f"{tab_r.get('high',{}).get('frobenius',0):.4f}")

    log.info(f"\n  Report: {LOG_PATH}")


if __name__ == "__main__":
    log.info("=" * 70)
    log.info("  CLOAK CLI — MULTI-STRENGTH EFFECTIVENESS VALIDATION")
    log.info("=" * 70)

    client = get_client()
    text_r = image_r = tab_r = None

    try:
        text_r = validate_text_all_strengths(client)
    except Exception as e:
        log.error(f"  Text failed: {e}")

    try:
        image_r = validate_image_all_strengths(client)
    except Exception as e:
        log.error(f"  Image failed: {e}")

    try:
        tab_r = validate_tabular_all_strengths()
    except Exception as e:
        log.error(f"  Tabular failed: {e}")

    print_final(text_r, image_r, tab_r)

    results = {"text": text_r, "image": image_r, "tabular": tab_r}
    Path("demo/high_strength_results.json").write_text(
        json.dumps(results, indent=2, default=str))
    log.info(f"  API cost: ${client.total_cost_estimate:.4f}")
