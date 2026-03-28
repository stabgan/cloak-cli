# Cloak CLI

**Universal Adversarial Watermarking for the AI Era.**

Cloak is a lightweight, open-source CLI tool that applies adversarial perturbations to audio, text, and tabular data — rendering it mathematically useless for AI training and RAG pipelines while preserving perfect fidelity for human consumers.

## Install

```bash
pip install -e ".[dev]"
```

## Usage

```bash
# Audio: PGD attack against Whisper encoder
cloak apply podcast.wav --type audio --strength medium

# Text: Homoglyph injection + structural perturbation
cloak apply article.md --type text --method homoglyph > article_safe.md

# Tabular: Gaussian noise + categorical swapping
cloak apply data.csv --type tabular --inplace

# Batch: Process entire directory
cloak apply ./assets/stems/ --type audio --strength high
```

## Modalities

| Modality | Mechanism | Success Metric |
|----------|-----------|----------------|
| **Audio** | PGD against quantized Whisper + psychoacoustic masking | >40% WER, PESQ ≥ 3.5 |
| **Text** | Homoglyph injection, semantic shifting, structural perturbation | Fails top-5 RAG retrieval |
| **Tabular** | Bounded Gaussian noise + categorical proximity swapping | >15% accuracy degradation |

## Options

| Flag | Description | Default |
|------|-------------|---------|
| `--type` | Data modality: audio, text, tabular | Required |
| `--strength` | Perturbation level: low, medium, high | medium |
| `--method` | Text method: homoglyph, semantic, structural, all | all |
| `--inplace` | Overwrite original file | false |
| `--output` | Explicit output path | auto |
| `--seed` | Random seed for reproducibility | random |

## Strength Profiles

- **low**: Minimal perturbation, highest fidelity
- **medium**: Balanced perturbation vs. fidelity (recommended)
- **high**: Maximum perturbation, some fidelity trade-off

## Testing

```bash
# Run fast tests
pytest tests/ -v

# Run all tests including slow (requires model downloads)
pytest tests/ -v -m ""

# Run with coverage
pytest tests/ --cov=cloak --cov-report=term-missing
```

## Architecture

```
cloak/
├── cli.py              # Typer CLI entry point
├── models.py           # Enums, configs, metrics, results
├── exceptions.py       # Custom exception hierarchy
├── io.py               # File discovery and I/O
├── audio/
│   ├── engine.py       # PGD attack + quality validation
│   └── masker.py       # Psychoacoustic masking
├── text/
│   ├── engine.py       # Text cloaking orchestrator
│   ├── homoglyph.py    # Unicode confusable injection
│   ├── semantic.py     # Adversarial synonym replacement
│   └── structural.py   # Zero-width character insertion
└── tabular/
    └── engine.py       # Gaussian noise + categorical swapping
```

## Core Principles

- **Zero-Training Infrastructure**: Uses white-box attacks against existing encoders
- **Local Execution First**: All processing runs locally, no data leaves your machine
- **Defense in Depth**: Multiple perturbation layers per modality

## License

MIT
