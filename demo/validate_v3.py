#!/usr/bin/env python3
"""Cloak CLI v3 — Fresh validation with targeted PGD + Ollama + aggressive tabular.
Output: demo/v3_report.log
"""
from __future__ import annotations
import json, logging, math, os, sys, time, importlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Force fresh imports
for mod_name in list(sys.modules.keys()):
    if mod_name.startswith("cloak"):
        del sys.modules[mod_name]

LOG = Path(__file__).resolve().parent / "v3_report.log"
logging.basicConfig(level=logging.INFO, format="%(message)s",
    handlers=[logging.FileHandler(LOG, mode="w"), logging.StreamHandler(sys.stdout)])
log = logging.getLogger("v3")

CREDS = Path(__file__).resolve().parents[2] / "api_credentials.json"
GEMMA = "google.gemma-3-27b-it"
QWEN_VL = "qwen.qwen3-vl-235b-a22b"

# Fix ffmpeg PATH globally
try:
    import imageio_ffmpeg
    os.environ["PATH"] = os.path.dirname(imageio_ffmpeg.get_ffmpeg_exe()) + ":" + os.environ.get("PATH", "")
except ImportError:
    pass

def get_client():
    from tests.effectiveness.bedrock_client import BedrockClient
    return BedrockClient.from_credentials_file(CREDS)

def sbert_sim(a, b):
    from tests.effectiveness.metrics import measure_semantic_similarity
    return measure_semantic_similarity(a, b)

log.info("=" * 70)
log.info("  CLOAK v3 — TARGETED PGD + OLLAMA + AGGRESSIVE TABULAR")
log.info("=" * 70)

client = get_client()
R = {}

# ── 1. TEXT ───────────────────────────────────────────────────────────
log.info("\n[1/4] TEXT (Ollama sentence rewriting + Gemma 3 27B)")
try:
    from cloak.models import TEXT_STRENGTH_PROFILES, Strength
    from cloak.text.engine import TextEngine

    txt = (
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars "
        "in Paris, France. It was designed by Gustave Eiffel and completed in "
        "1889 for the World's Fair. Standing at 300 metres tall, it was the "
        "tallest man-made structure until the Chrysler Building in 1930. The "
        "tower is composed of over 18000 iron pieces joined by 2.5 million "
        "rivets. It attracts nearly seven million visitors each year."
    )
    prompt = "Summarize in 2 sentences:\n\n{text}"
    orig_sum = client.chat(GEMMA, [{"role": "user", "content": prompt.format(text=txt)}], max_tokens=200)
    log.info(f"  baseline: {orig_sum[:100]}...")

    for s in [Strength.medium, Strength.high]:
        cfg = TEXT_STRENGTH_PROFILES[s]
        eng = TextEngine(cfg, seed=42)
        cloaked, m = eng.cloak(txt)
        clk_sum = client.chat(GEMMA, [{"role": "user", "content": prompt.format(text=cloaked)}], max_tokens=200)
        ss = sbert_sim(orig_sum, clk_sum)
        es = sbert_sim(txt, cloaked)
        log.info(f"  {s.value:>6s}: sum_sim={ss:.4f} emb_sim={es:.4f} edits={m.tokens_shifted} hg={m.homoglyphs_injected}")
        R[f"text_{s.value}"] = {"summary_sim": ss, "embed_sim": es, "edits": m.tokens_shifted}
except Exception as e:
    log.error(f"  TEXT FAILED: {e}")
    import traceback; traceback.print_exc()

# ── 2. IMAGE (targeted PGD) ──────────────────────────────────────────
log.info("\n[2/4] IMAGE (targeted PGD + Qwen3 VL 235B)")
try:
    from PIL import Image, ImageDraw
    from cloak.image.engine import ImageEngine, _TARGET_CONCEPTS
    from cloak.io import load_image, save_image
    from cloak.models import IMAGE_STRENGTH_PROFILES

    img = Image.new("RGB", (256, 256), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.ellipse([60, 60, 196, 196], fill=(255, 0, 0))
    draw.rectangle([10, 10, 80, 50], fill=(0, 0, 255))
    draw.polygon([(200, 180), (160, 240), (240, 240)], fill=(0, 128, 0))
    draw.text((80, 110), "TEST", fill=(0, 0, 0))
    op = Path("demo/originals/v3_image.png")
    img.save(str(op))

    log.info(f"  target concepts available: {len(_TARGET_CONCEPTS)}")
    prompt = "Describe this image. What shapes, colors, text do you see?"
    orig_desc = client.describe_image(QWEN_VL, op, prompt)
    log.info(f"  baseline: {orig_desc[:100]}...")

    for s in [Strength.medium, Strength.high]:
        cfg = IMAGE_STRENGTH_PROFILES[s]
        eng = ImageEngine(cfg)
        t = load_image(op)
        t0 = time.monotonic()
        cloaked, m = eng.cloak(t)
        elapsed = time.monotonic() - t0
        cp = Path(f"demo/cloaked/v3_image_{s.value}.png")
        save_image(cloaked, cp)
        cd = client.describe_image(QWEN_VL, cp, prompt)
        ds = sbert_sim(orig_desc, cd)
        log.info(f"  {s.value:>6s}: desc_sim={ds:.4f} clip_cos={m.clip_cosine_similarity:.4f} "
                 f"lpips={m.lpips:.4f} ssim={m.ssim:.4f} linf={m.perturbation_l_inf:.4f} t={elapsed:.0f}s")
        R[f"image_{s.value}"] = {"desc_sim": ds, "clip_cos": m.clip_cosine_similarity,
            "lpips": m.lpips, "ssim": m.ssim}
except Exception as e:
    log.error(f"  IMAGE FAILED: {e}")
    import traceback; traceback.print_exc()

# ── 3. TABULAR ────────────────────────────────────────────────────────
log.info("\n[3/4] TABULAR (aggressive correlation breaking + RandomForest)")
try:
    import numpy as np, pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score
    from cloak.models import TABULAR_STRENGTH_PROFILES
    from cloak.tabular.engine import TabularEngine

    rng = np.random.default_rng(42)
    n = 500; X = rng.standard_normal((n, 5))
    y = ((X @ np.array([0.5, -0.3, 0.4, -0.2, 0.1]) + rng.normal(0, 0.3, size=n)) > 0).astype(int)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
    df["cat"] = rng.choice(["A", "B", "C"], size=n); df["target"] = y
    oa = cross_val_score(RandomForestClassifier(n_estimators=50, random_state=42), X, y, cv=5).mean()
    log.info(f"  baseline acc: {oa:.4f}")

    for s in [Strength.medium, Strength.high]:
        cfg = TABULAR_STRENGTH_PROFILES[s]
        eng = TabularEngine(cfg, seed=42)
        cdf, m = eng.cloak(df)
        Xc = cdf[[f"f{i}" for i in range(5)]].values
        ca = cross_val_score(RandomForestClassifier(n_estimators=50, random_state=42), Xc, y, cv=5).mean()
        drop = oa - ca
        oc = df[[f"f{i}" for i in range(5)]].corr().values
        cc = cdf[[f"f{i}" for i in range(5)]].corr().values
        frob = float(np.linalg.norm(oc - cc, "fro"))
        log.info(f"  {s.value:>6s}: acc={ca:.4f} drop={drop:.4f} frob={frob:.4f} "
                 f"swaps={m.categorical_swaps} corr_deg={m.correlation_degradation:.4f}")
        R[f"tabular_{s.value}"] = {"accuracy": ca, "drop": drop, "frobenius": frob}
except Exception as e:
    log.error(f"  TABULAR FAILED: {e}")
    import traceback; traceback.print_exc()

# ── 4. AUDIO ──────────────────────────────────────────────────────────
log.info("\n[4/4] AUDIO (PGD + local Whisper WER)")
try:
    import soundfile as sf, torch
    from cloak.audio.engine import AudioEngine
    from cloak.models import AUDIO_STRENGTH_PROFILES

    sr = 16000; t = torch.linspace(0, 3.0, 48000)
    wf = sum(torch.sin(2 * math.pi * f * t) for f in [100, 300, 1000, 3000]) / 4
    gen = torch.Generator().manual_seed(42)
    wf = (wf + torch.randn(48000, generator=gen) * 0.01).clamp(-1, 1)

    cfg = AUDIO_STRENGTH_PROFILES[Strength.medium]
    eng = AudioEngine(cfg)
    cloaked, m = eng.cloak(wf)
    log.info(f"  pesq={m.pesq:.2f} snr={m.snr_db:.1f}dB linf={m.perturbation_l_inf:.6f}")

    try:
        import whisper
        model = whisper.load_model("tiny")
        sf.write("/tmp/v3_orig.wav", wf.numpy(), sr)
        sf.write("/tmp/v3_cloak.wav", cloaked.numpy(), sr)
        or_ = model.transcribe("/tmp/v3_orig.wav")
        cr_ = model.transcribe("/tmp/v3_cloak.wav")
        log.info(f"  orig:  '{or_['text'][:80]}'")
        log.info(f"  cloak: '{cr_['text'][:80]}'")
        from tests.effectiveness.metrics import measure_wer
        wer = measure_wer(or_["text"], cr_["text"])
        log.info(f"  WER: {wer:.4f}")
        R["audio"] = {"pesq": m.pesq, "snr": m.snr_db, "wer": wer}
    except Exception as e2:
        log.info(f"  Whisper eval failed: {e2}")
        R["audio"] = {"pesq": m.pesq, "snr": m.snr_db, "wer": "N/A"}
except Exception as e:
    log.error(f"  AUDIO FAILED: {e}")

# ── REPORT ────────────────────────────────────────────────────────────
log.info("\n" + "=" * 70)
log.info("  FINAL REPORT")
log.info("=" * 70)
log.info(f"\n  {'Test':<35s} {'Value':>10s} {'Target':>10s} {'Pass':>6s}")
log.info(f"  {'-'*35} {'-'*10} {'-'*10} {'-'*6}")

checks = []
for k, r in R.items():
    if k.startswith("text_"):
        s = k.split("_")[1]
        checks.append((f"Text {s} summary sim", r["summary_sim"], "<0.70", r["summary_sim"] < 0.70))
        checks.append((f"Text {s} embed sim", r["embed_sim"], "<0.85", r["embed_sim"] < 0.85))
    elif k.startswith("image_"):
        s = k.split("_")[1]
        checks.append((f"Image {s} desc sim", r["desc_sim"], "<0.60", r["desc_sim"] < 0.60))
        checks.append((f"Image {s} CLIP cos", r["clip_cos"], "<0.80", r["clip_cos"] < 0.80))
    elif k.startswith("tabular_"):
        s = k.split("_")[1]
        checks.append((f"Tabular {s} acc drop", r["drop"], ">0.20", r["drop"] > 0.20))
    elif k == "audio" and isinstance(r.get("wer"), float):
        checks.append(("Audio WER", r["wer"], ">0.40", r["wer"] > 0.40))

for name, val, target, passed in checks:
    v = f"{val:.4f}" if isinstance(val, float) else str(val)
    log.info(f"  {name:<35s} {v:>10s} {target:>10s} {'✓' if passed else '✗':>6s}")

pc = sum(1 for _, _, _, p in checks if p)
log.info(f"\n  SCORE: {pc}/{len(checks)} passed")
log.info(f"  API cost: ${client.total_cost_estimate:.4f}")
log.info(f"  Report: {LOG}")
Path("demo/v3_results.json").write_text(json.dumps(R, indent=2, default=str))
