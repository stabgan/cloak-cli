"""Typer CLI entry point for Cloak — adversarial watermarking tool."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.progress import Progress

from cloak.exceptions import CloakError
from cloak.models import (
    AUDIO_STRENGTH_PROFILES,
    IMAGE_STRENGTH_PROFILES,
    TABULAR_STRENGTH_PROFILES,
    TEXT_STRENGTH_PROFILES,
    VIDEO_STRENGTH_PROFILES,
    CloakResult,
    Modality,
    Strength,
    TextConfig,
    TextMethod,
)

app = typer.Typer(name="cloak", help="Universal Adversarial Watermarking for the AI Era.")
console = Console(stderr=True)


def _default_output_path(input_path: Path) -> Path:
    """Append '_cloaked' before the file extension."""
    return input_path.with_stem(input_path.stem + "_cloaked")


def _resolve_seed(seed: int | None) -> int | None:
    """Return the user seed or None (engines use secrets.SystemRandom internally)."""
    return seed


def _cloak_audio(
    file: Path,
    strength: Strength,
    seed: int | None,
    inplace: bool,
    output: Path | None,
    *,
    engine=None,
) -> CloakResult:
    """Cloak a single audio file."""
    from cloak.audio.engine import AudioEngine
    from cloak.io import atomic_write, load_audio, save_audio

    config = AUDIO_STRENGTH_PROFILES[strength]
    if engine is None:
        engine = AudioEngine(config)

    waveform = load_audio(file, sample_rate=config.sample_rate)

    t0 = time.monotonic()
    cloaked, metrics = engine.cloak(waveform)
    elapsed = time.monotonic() - t0

    if output:
        out_path = output
    elif inplace:
        out_path = file
    else:
        out_path = _default_output_path(file)

    if inplace:
        atomic_write(lambda p: save_audio(cloaked, p, config.sample_rate), file)
    else:
        save_audio(cloaked, out_path, config.sample_rate)

    return CloakResult(
        input_path=file,
        output_path=out_path,
        modality="audio",
        strength=strength.value,
        metrics=metrics,
        elapsed_seconds=elapsed,
        success=True,
    )


def _cloak_text(
    file: Path,
    strength: Strength,
    method: TextMethod | None,
    seed: int | None,
    inplace: bool,
    output: Path | None,
    *,
    engine=None,
) -> CloakResult:
    """Cloak a single text file."""
    from cloak.io import atomic_write, load_text, save_text
    from cloak.text.engine import TextEngine

    config = TEXT_STRENGTH_PROFILES[strength]
    if method and method != TextMethod.all:
        # Override methods list to only the selected one
        config = TextConfig(
            homoglyph_density=config.homoglyph_density,
            semantic_edit_budget=config.semantic_edit_budget,
            sbert_threshold=config.sbert_threshold,
            llm_model=config.llm_model,
            methods=[method.value],
        )
    if engine is None:
        engine = TextEngine(config, seed=seed)

    content = load_text(file)

    t0 = time.monotonic()
    cloaked, metrics = engine.cloak(content)
    elapsed = time.monotonic() - t0

    # Determine output destination
    if output:
        out_path = output
        save_text(cloaked, out_path)
    elif inplace:
        out_path = file
        atomic_write(lambda p: save_text(cloaked, p), file)
    else:
        # Print to stdout when no --output and no --inplace
        print(cloaked)
        out_path = Path("-")  # sentinel for stdout

    return CloakResult(
        input_path=file,
        output_path=out_path,
        modality="text",
        strength=strength.value,
        metrics=metrics,
        elapsed_seconds=elapsed,
        success=True,
    )


def _cloak_tabular(
    file: Path,
    strength: Strength,
    seed: int | None,
    inplace: bool,
    output: Path | None,
    *,
    engine=None,
) -> CloakResult:
    """Cloak a single tabular file."""
    from cloak.io import atomic_write, load_tabular, save_tabular
    from cloak.tabular.engine import TabularEngine

    config = TABULAR_STRENGTH_PROFILES[strength]
    if engine is None:
        engine = TabularEngine(config, seed=seed)

    df = load_tabular(file)

    t0 = time.monotonic()
    cloaked, metrics = engine.cloak(df)
    elapsed = time.monotonic() - t0

    if output:
        out_path = output
    elif inplace:
        out_path = file
    else:
        out_path = _default_output_path(file)

    if inplace:
        atomic_write(lambda p: save_tabular(cloaked, p), file)
    else:
        save_tabular(cloaked, out_path)

    return CloakResult(
        input_path=file,
        output_path=out_path,
        modality="tabular",
        strength=strength.value,
        metrics=metrics,
        elapsed_seconds=elapsed,
        success=True,
    )


def _cloak_image(
    file: Path,
    strength: Strength,
    seed: int | None,
    inplace: bool,
    output: Path | None,
    *,
    engine=None,
) -> CloakResult:
    """Cloak a single image file."""
    from cloak.image.engine import ImageEngine
    from cloak.io import atomic_write, load_image, save_image

    config = IMAGE_STRENGTH_PROFILES[strength]
    if engine is None:
        engine = ImageEngine(config)

    image_tensor = load_image(file)

    t0 = time.monotonic()
    cloaked, metrics = engine.cloak(image_tensor)
    elapsed = time.monotonic() - t0

    if output:
        out_path = output
    elif inplace:
        out_path = file
    else:
        out_path = _default_output_path(file)

    if inplace:
        atomic_write(lambda p: save_image(cloaked, p), file)
    else:
        save_image(cloaked, out_path)

    return CloakResult(
        input_path=file,
        output_path=out_path,
        modality="image",
        strength=strength.value,
        metrics=metrics,
        elapsed_seconds=elapsed,
        success=True,
    )


def _cloak_video(
    file: Path,
    strength: Strength,
    seed: int | None,
    inplace: bool,
    output: Path | None,
    *,
    engine=None,
) -> CloakResult:
    """Cloak a single video file."""
    from cloak.video.engine import VideoEngine

    config = VIDEO_STRENGTH_PROFILES[strength]
    if engine is None:
        engine = VideoEngine(config)

    t0 = time.monotonic()
    engine_out, metrics = engine.cloak(file)
    elapsed = time.monotonic() - t0

    if output:
        out_path = output
    elif inplace:
        out_path = file
    else:
        out_path = _default_output_path(file)

    # VideoEngine writes to a _cloaked path internally; move if needed
    if engine_out != out_path:
        engine_out.replace(out_path)

    return CloakResult(
        input_path=file,
        output_path=out_path,
        modality="video",
        strength=strength.value,
        metrics=metrics,
        elapsed_seconds=elapsed,
        success=True,
    )


def _print_result(result: CloakResult) -> None:
    """Print a summary of a cloaking result."""
    if result.success:
        console.print(
            f"[green]✓[/green] {result.input_path.name} → {result.output_path} "
            f"({result.elapsed_seconds:.2f}s)"
        )
    else:
        console.print(f"[red]✗[/red] {result.input_path.name}: failed")


@app.command()
def apply(
    path: Path = typer.Argument(..., help="File or directory to cloak"),
    type: Modality = typer.Option(..., "--type", "-t", help="Data modality"),
    strength: Strength = typer.Option(Strength.medium, "--strength", "-s", help="Perturbation strength"),
    method: Optional[TextMethod] = typer.Option(None, "--method", "-m", help="Text method (text modality only)"),
    inplace: bool = typer.Option(False, "--inplace", help="Overwrite original file"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output file path"),
    seed: Optional[int] = typer.Option(None, "--seed", help="Random seed for reproducibility"),
) -> None:
    """Apply adversarial cloaking to files."""
    from cloak.io import discover_files

    try:
        files = discover_files(path, type.value)
    except (FileNotFoundError, ValueError, CloakError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if not files:
        console.print("[yellow]No matching files found.[/yellow]")
        raise typer.Exit(code=0)

    # When --output is given with multiple files, it's ambiguous
    if output and len(files) > 1:
        console.print("[red]Error:[/red] --output cannot be used with multiple files. Use --inplace or omit --output.")
        raise typer.Exit(code=1)

    # Resolve seed: use secrets.SystemRandom when no seed provided
    effective_seed = seed

    # Create engines once for batch reuse (Task 13.2: lazy loading + caching)
    audio_engine = None
    text_engine = None
    tabular_engine = None
    image_engine = None
    video_engine = None

    results: list[CloakResult] = []
    use_progress = len(files) > 1

    def _process_file(file: Path) -> CloakResult:
        nonlocal audio_engine, text_engine, tabular_engine, image_engine, video_engine

        if type == Modality.audio:
            if audio_engine is None:
                from cloak.audio.engine import AudioEngine
                audio_engine = AudioEngine(AUDIO_STRENGTH_PROFILES[strength])
            return _cloak_audio(file, strength, effective_seed, inplace, output, engine=audio_engine)

        elif type == Modality.text:
            if text_engine is None:
                from cloak.text.engine import TextEngine
                config = TEXT_STRENGTH_PROFILES[strength]
                if method and method != TextMethod.all:
                    config = TextConfig(
                        homoglyph_density=config.homoglyph_density,
                        semantic_edit_budget=config.semantic_edit_budget,
                        sbert_threshold=config.sbert_threshold,
                        llm_model=config.llm_model,
                        methods=[method.value],
                    )
                text_engine = TextEngine(config, seed=effective_seed)
            return _cloak_text(file, strength, method, effective_seed, inplace, output, engine=text_engine)

        elif type == Modality.image:
            if image_engine is None:
                from cloak.image.engine import ImageEngine
                image_engine = ImageEngine(IMAGE_STRENGTH_PROFILES[strength])
            return _cloak_image(file, strength, effective_seed, inplace, output, engine=image_engine)

        elif type == Modality.video:
            if video_engine is None:
                from cloak.video.engine import VideoEngine
                video_engine = VideoEngine(VIDEO_STRENGTH_PROFILES[strength])
            return _cloak_video(file, strength, effective_seed, inplace, output, engine=video_engine)

        else:  # tabular
            if tabular_engine is None:
                from cloak.tabular.engine import TabularEngine
                tabular_engine = TabularEngine(TABULAR_STRENGTH_PROFILES[strength], seed=effective_seed)
            return _cloak_tabular(file, strength, effective_seed, inplace, output, engine=tabular_engine)

    try:
        if use_progress:
            with Progress(console=console) as progress:
                task = progress.add_task("Cloaking files...", total=len(files))
                for file in files:
                    result = _process_file(file)
                    results.append(result)
                    _print_result(result)
                    progress.advance(task)
        else:
            for file in files:
                result = _process_file(file)
                results.append(result)
                _print_result(result)
    except CloakError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
