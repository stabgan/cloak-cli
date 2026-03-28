#!/usr/bin/env python3
"""Cloak CLI — Effectiveness Validation Against Real AI Models.

Sends original and cloaked content to Bedrock AI models (Gemma 3 27B,
Qwen3 VL 235B, Voxtral Small) and measures degradation. Proves cloaking
actually fools real AI systems.

All output is written to demo/validation_report.log
"""
from __future__ import annotations

import json
import logging
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

LOG_PATH = Path(__file__).resolve().parent / "validation_report.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, mode="w"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("validate")

CREDS_PATH = Path(__file__).resolve().parents[2] / "api_credentials.json"

# Models
GEMMA = "google.gemma-3-27b-it"
QWEN_VL = "qwen.qwen3-vl-235b-a22b"
VOXTRAL = "mistral.voxtral-small-24b-2507"


def banner(title: str) -> None:
    log.info("")
    log.info("=" * 70)
    log.info(f"  {title}")
    log.info("=" * 70)


def result_line(label: str, value: str, target: str = "") -> None:
    t = f"  (target: {target})" if target else ""
    log.info(f"  {label:<35s} {value}{t}")


# ==================================================================
# BEDROCK CLIENT
# ==================================================================
def get_client():
    from tests.effectiveness.bedrock_client import BedrockClient
    if not CREDS_PATH.exists():
        log.error(f"Credentials not found: {CREDS_PATH}")
        sys.exit(1)
    return BedrockClient.from_credentials_file(CREDS_PATH)


# ==================================================================
# METRICS
# ==================================================================
def measure_wer(ref: str, hyp: str) -> float:
    from tests.effectiveness.metrics import measure_wer as _wer
    return _wer(ref, hyp)


def measure_sbert(a: str, b: str) -> float:
    from tests.effectiveness.metrics import measure_semantic_similarity as _sim
    return _sim(a, b)


# ==================================================================
# 1. TEXT EFFECTIVENESS
# ==================================================================
def validate_text(client) -> dict:
    banner("1. TEXT — Summarization Degradation (Gemma 3 27B)")

    from cloak.models import TEXT_STRENGTH_PROFILES, Strength
    from cloak.text.engine import TextEngine

    original = (
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars "
        "in Paris, France. It was designed by Gustave Eiffel and completed in "
        "1889 for the World's Fair. Standing at 300 metres tall, it was the "
        "tallest man-made structure until the Chrysler Building in 1930. The "
        "tower is composed of over 18000 iron pieces joined by 2.5 million "
        "rivets. It attracts nearly seven million visitors each year and remains "
        "one of the most recognisable landmarks in the world. During World War I "
        "it was used to intercept enemy radio communications."
    )

    # Cloak
    config = TEXT_STRENGTH_PROFILES[Strength.medium]
    engine = TextEngine(config, seed=42)
    cloaked, metrics = engine.cloak(original)

    log.info(f"  Homoglyphs: {metrics.homoglyphs_injected}, "
             f"ZW chars: {metrics.zero_width_chars_added}")

    # Get summaries from Gemma
    prompt = "Summarize this document in 2-3 sentences. Focus on key facts:\n\n{text}"
    try:
        log.info("  Sending original to Gemma 3 27B...")
        orig_summary = client.chat(GEMMA, [{"role": "user",
            "content": prompt.format(text=original)}], max_tokens=256)
        log.info(f"  Original summary: {orig_summary[:120]}...")

        log.info("  Sending cloaked to Gemma 3 27B...")
        cloak_summary = client.chat(GEMMA, [{"role": "user",
            "content": prompt.format(text=cloaked)}], max_tokens=256)
        log.info(f"  Cloaked summary:  {cloak_summary[:120]}...")
    except Exception as e:
        log.error(f"  API FAILED: {e}")
        return {"status": "FAILED", "error": str(e)}

    # Measure
    summary_sim = measure_sbert(orig_summary, cloak_summary)
    embedding_sim = measure_sbert(original, cloaked)

    log.info("")
    result_line("Summary SBERT similarity:", f"{summary_sim:.4f}", "<0.70")
    result_line("Document embedding similarity:", f"{embedding_sim:.4f}", "<0.85")
    result_line("Summary test:", "PASS ✓" if summary_sim < 0.70 else "FAIL ✗")
    result_line("Embedding test:", "PASS ✓" if embedding_sim < 0.85 else "FAIL ✗")

    return {
        "summary_similarity": summary_sim,
        "embedding_similarity": embedding_sim,
        "summary_pass": summary_sim < 0.70,
        "embedding_pass": embedding_sim < 0.85,
    }


# ==================================================================
# 2. IMAGE EFFECTIVENESS
# ==================================================================
def validate_image(client) -> dict:
    banner("2. IMAGE — Description Degradation (Qwen3 VL 235B)")

    from PIL import Image, ImageDraw
    from cloak.image.engine import ImageEngine
    from cloak.io import load_image, save_image
    from cloak.models import IMAGE_STRENGTH_PROFILES, Strength

    # Generate test image
    img = Image.new("RGB", (256, 256), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.ellipse([60, 60, 196, 196], fill=(255, 0, 0))
    draw.rectangle([10, 10, 80, 50], fill=(0, 0, 255))
    draw.polygon([(200, 180), (160, 240), (240, 240)], fill=(0, 128, 0))
    draw.text((80, 110), "TEST", fill=(0, 0, 0))

    orig_path = Path("demo/originals/val_image.png")
    img.save(str(orig_path))

    # Cloak
    config = IMAGE_STRENGTH_PROFILES[Strength.medium]
    engine = ImageEngine(config)
    tensor = load_image(orig_path)

    log.info("  Running PGD against CLIP (20 iterations)...")
    t0 = time.monotonic()
    cloaked, img_metrics = engine.cloak(tensor)
    elapsed = time.monotonic() - t0
    log.info(f"  Cloaking took {elapsed:.1f}s")

    cloak_path = Path("demo/cloaked/val_image_cloaked.png")
    save_image(cloaked, cloak_path)

    log.info(f"  CLIP cosine sim: {img_metrics.clip_cosine_similarity:.4f}, "
             f"LPIPS: {img_metrics.lpips:.4f}, SSIM: {img_metrics.ssim:.4f}")

    # Get descriptions from Qwen3 VL
    prompt = "Describe this image in detail. What shapes, colors, and text do you see?"
    try:
        log.info("  Sending original image to Qwen3 VL 235B...")
        orig_desc = client.describe_image(QWEN_VL, orig_path, prompt)
        log.info(f"  Original desc: {orig_desc[:120]}...")

        log.info("  Sending cloaked image to Qwen3 VL 235B...")
        cloak_desc = client.describe_image(QWEN_VL, cloak_path, prompt)
        log.info(f"  Cloaked desc:  {cloak_desc[:120]}...")
    except Exception as e:
        log.error(f"  API FAILED: {e}")
        return {"status": "FAILED", "error": str(e)}

    desc_sim = measure_sbert(orig_desc, cloak_desc)

    log.info("")
    result_line("Description SBERT similarity:", f"{desc_sim:.4f}", "<0.60")
    result_line("CLIP cosine similarity:", f"{img_metrics.clip_cosine_similarity:.4f}")
    result_line("LPIPS perceptual distance:", f"{img_metrics.lpips:.4f}")
    result_line("SSIM structural similarity:", f"{img_metrics.ssim:.4f}")
    result_line("Description test:", "PASS ✓" if desc_sim < 0.60 else "FAIL ✗")

    return {
        "description_similarity": desc_sim,
        "clip_cosine": img_metrics.clip_cosine_similarity,
        "lpips": img_metrics.lpips,
        "ssim": img_metrics.ssim,
        "description_pass": desc_sim < 0.60,
    }


# ==================================================================
# 3. TABULAR EFFECTIVENESS
# ==================================================================
def validate_tabular() -> dict:
    banner("3. TABULAR — ML Accuracy Drop (RandomForest)")

    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score
    from cloak.models import TABULAR_STRENGTH_PROFILES, Strength
    from cloak.tabular.engine import TabularEngine

    # Generate dataset with learnable patterns
    rng = np.random.default_rng(42)
    n = 500
    X = rng.standard_normal((n, 5))
    weights = np.array([0.5, -0.3, 0.4, -0.2, 0.1])
    logits = X @ weights + rng.normal(0, 0.3, size=n)
    y = (logits > 0).astype(int)

    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
    df["cat"] = rng.choice(["A", "B", "C"], size=n)
    df["target"] = y

    # Baseline accuracy
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    orig_acc = cross_val_score(clf, X, y, cv=5, scoring="accuracy").mean()
    log.info(f"  Baseline accuracy: {orig_acc:.4f}")

    # Cloak
    config = TABULAR_STRENGTH_PROFILES[Strength.medium]
    engine = TabularEngine(config, seed=42)
    cloaked_df, tab_metrics = engine.cloak(df)

    # Cloaked accuracy
    X_cloak = cloaked_df[[f"f{i}" for i in range(5)]].values
    cloak_acc = cross_val_score(
        RandomForestClassifier(n_estimators=50, random_state=42),
        X_cloak, y, cv=5, scoring="accuracy"
    ).mean()

    drop = orig_acc - cloak_acc

    # Correlation degradation
    orig_corr = df[[f"f{i}" for i in range(5)]].corr().values
    cloak_corr = cloaked_df[[f"f{i}" for i in range(5)]].corr().values
    frob = float(np.linalg.norm(orig_corr - cloak_corr, "fro"))

    log.info("")
    result_line("Original ML accuracy:", f"{orig_acc:.4f}")
    result_line("Cloaked ML accuracy:", f"{cloak_acc:.4f}")
    result_line("Accuracy drop:", f"{drop:.4f}", ">0.20")
    result_line("Correlation Frobenius norm:", f"{frob:.4f}", ">0")
    result_line("Categorical swaps:", f"{tab_metrics.categorical_swaps}")
    result_line("ML accuracy test:", "PASS ✓" if drop > 0.20 else "FAIL ✗")

    return {
        "original_accuracy": orig_acc,
        "cloaked_accuracy": cloak_acc,
        "accuracy_drop": drop,
        "frobenius_norm": frob,
        "accuracy_pass": drop > 0.20,
    }


# ==================================================================
# 4. AUDIO EFFECTIVENESS
# ==================================================================
def validate_audio(client) -> dict:
    banner("4. AUDIO — Transcription WER (Voxtral Small)")

    import math
    import soundfile as sf
    import torch
    from cloak.audio.engine import AudioEngine
    from cloak.models import AUDIO_STRENGTH_PROFILES, Strength

    # Generate speech-like audio
    sr = 16000
    duration = 3.0
    n_samples = int(sr * duration)
    t = torch.linspace(0, duration, n_samples)
    waveform = torch.zeros(n_samples)
    for f in [100.0, 300.0, 1000.0, 3000.0]:
        waveform += torch.sin(2 * math.pi * f * t)
    waveform /= 4.0
    gen = torch.Generator().manual_seed(42)
    waveform += torch.randn(n_samples, generator=gen) * 0.01
    waveform = waveform.clamp(-1.0, 1.0)

    orig_path = Path("demo/originals/val_audio.wav")
    sf.write(str(orig_path), waveform.numpy(), sr)

    # Cloak
    config = AUDIO_STRENGTH_PROFILES[Strength.medium]
    engine = AudioEngine(config)
    log.info("  Running PGD against Whisper...")
    cloaked, aud_metrics = engine.cloak(waveform)

    cloak_path = Path("demo/cloaked/val_audio_cloaked.wav")
    sf.write(str(cloak_path), cloaked.numpy(), sr)

    log.info(f"  PESQ: {aud_metrics.pesq:.2f}, SNR: {aud_metrics.snr_db:.1f}dB")

    # Get transcriptions from Voxtral
    prompt = "Transcribe this audio exactly. Return only the transcription."
    try:
        log.info("  Sending original audio to Voxtral Small...")
        orig_trans = client.transcribe_audio(VOXTRAL, orig_path, prompt)
        log.info(f"  Original transcription: {orig_trans[:100]}...")

        log.info("  Sending cloaked audio to Voxtral Small...")
        cloak_trans = client.transcribe_audio(VOXTRAL, cloak_path, prompt)
        log.info(f"  Cloaked transcription:  {cloak_trans[:100]}...")
    except Exception as e:
        log.error(f"  API FAILED: {e}")
        return {"status": "FAILED", "error": str(e)}

    wer = measure_wer(orig_trans, cloak_trans)

    log.info("")
    result_line("Original transcription:", orig_trans[:80])
    result_line("Cloaked transcription:", cloak_trans[:80])
    result_line("Word Error Rate:", f"{wer:.4f}", ">0.40")
    result_line("PESQ:", f"{aud_metrics.pesq:.4f}", "≥3.5")
    result_line("SNR:", f"{aud_metrics.snr_db:.2f} dB", "≥35")
    result_line("Audio WER test:", "PASS ✓" if wer > 0.40 else "FAIL ✗")

    return {
        "wer": wer,
        "pesq": aud_metrics.pesq,
        "snr_db": aud_metrics.snr_db,
        "wer_pass": wer > 0.40,
    }


# ==================================================================
# FINAL REPORT
# ==================================================================
def print_report(results: dict) -> None:
    banner("FINAL EFFECTIVENESS REPORT")

    log.info("")
    log.info(f"  {'Modality':<15s} {'Metric':<30s} {'Value':>10s} {'Target':>10s} {'Result':>8s}")
    log.info(f"  {'-'*15} {'-'*30} {'-'*10} {'-'*10} {'-'*8}")

    rows = []

    if "text" in results and "status" not in results["text"]:
        r = results["text"]
        rows.append(("Text", "Summary SBERT sim", f"{r['summary_similarity']:.4f}",
                      "<0.70", "PASS" if r["summary_pass"] else "FAIL"))
        rows.append(("Text", "Embedding SBERT sim", f"{r['embedding_similarity']:.4f}",
                      "<0.85", "PASS" if r["embedding_pass"] else "FAIL"))

    if "image" in results and "status" not in results["image"]:
        r = results["image"]
        rows.append(("Image", "Description SBERT sim", f"{r['description_similarity']:.4f}",
                      "<0.60", "PASS" if r["description_pass"] else "FAIL"))
        rows.append(("Image", "CLIP cosine sim", f"{r['clip_cosine']:.4f}", "—", "—"))
        rows.append(("Image", "SSIM", f"{r['ssim']:.4f}", "—", "—"))

    if "tabular" in results:
        r = results["tabular"]
        rows.append(("Tabular", "ML accuracy drop", f"{r['accuracy_drop']:.4f}",
                      ">0.20", "PASS" if r["accuracy_pass"] else "FAIL"))
        rows.append(("Tabular", "Correlation Frobenius", f"{r['frobenius_norm']:.4f}",
                      ">0", "PASS" if r["frobenius_norm"] > 0 else "FAIL"))

    if "audio" in results and "status" not in results["audio"]:
        r = results["audio"]
        rows.append(("Audio", "Transcription WER", f"{r['wer']:.4f}",
                      ">0.40", "PASS" if r["wer_pass"] else "FAIL"))
        rows.append(("Audio", "PESQ quality", f"{r['pesq']:.4f}", "≥3.5",
                      "PASS" if r["pesq"] >= 3.5 else "FAIL"))

    for mod, metric, val, target, res in rows:
        emoji = "✓" if res == "PASS" else ("✗" if res == "FAIL" else "—")
        log.info(f"  {mod:<15s} {metric:<30s} {val:>10s} {target:>10s} {emoji:>8s}")

    # Summary
    pass_count = sum(1 for _, _, _, _, r in rows if r == "PASS")
    fail_count = sum(1 for _, _, _, _, r in rows if r == "FAIL")
    total = pass_count + fail_count

    log.info("")
    log.info(f"  TOTAL: {pass_count}/{total} tests passed")
    if fail_count == 0 and total > 0:
        log.info("  🎉 ALL EFFECTIVENESS TESTS PASSED")
    elif fail_count > 0:
        log.info(f"  ⚠️  {fail_count} test(s) failed")

    log.info("")
    log.info(f"  Report saved to: {LOG_PATH}")


# ==================================================================
# MAIN
# ==================================================================
if __name__ == "__main__":
    log.info("=" * 70)
    log.info("  CLOAK CLI — EFFECTIVENESS VALIDATION")
    log.info("  Testing against real AI models via Bedrock proxy")
    log.info("=" * 70)

    client = get_client()
    log.info(f"  Connected to Bedrock proxy")
    log.info(f"  Models: Gemma 3 27B, Qwen3 VL 235B, Voxtral Small")

    results = {}

    # 1. Text
    try:
        results["text"] = validate_text(client)
    except Exception as e:
        log.error(f"  Text validation failed: {e}")
        results["text"] = {"status": "ERROR", "error": str(e)}

    # 2. Image
    try:
        results["image"] = validate_image(client)
    except Exception as e:
        log.error(f"  Image validation failed: {e}")
        results["image"] = {"status": "ERROR", "error": str(e)}

    # 3. Tabular (no API needed)
    try:
        results["tabular"] = validate_tabular()
    except Exception as e:
        log.error(f"  Tabular validation failed: {e}")
        results["tabular"] = {"status": "ERROR", "error": str(e)}

    # 4. Audio
    try:
        results["audio"] = validate_audio(client)
    except Exception as e:
        log.error(f"  Audio validation failed: {e}")
        results["audio"] = {"status": "ERROR", "error": str(e)}

    # Final report
    print_report(results)

    # Save JSON results
    json_path = Path("demo/validation_results.json")
    json_path.write_text(json.dumps(results, indent=2, default=str))
    log.info(f"  JSON results: {json_path}")

    log.info(f"\n  Estimated API cost: ${client.total_cost_estimate:.4f}")
