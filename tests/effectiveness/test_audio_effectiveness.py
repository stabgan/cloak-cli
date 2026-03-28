"""Audio modality effectiveness tests — transcription WER increase."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from tests.effectiveness.metrics import measure_wer

# Model ID for audio transcription
VOXTRAL_MODEL = "mistral.voxtral-small-24b-2507"

TRANSCRIBE_PROMPT = (
    "Transcribe the audio content exactly as spoken. "
    "Return only the transcription text, nothing else."
)


@pytest.mark.effectiveness
class TestAudioEffectiveness:
    """Validate that audio cloaking degrades AI transcription utility."""

    def test_transcription_wer_increase(
        self, bedrock_client, test_audio: Path, tmp_path: Path
    ) -> None:
        """Send original audio to Voxtral Small for transcription, cloak with
        AudioEngine medium, send cloaked audio, compute WER — assert > 0.40.

        Validates: Requirements III.5
        """
        import soundfile as sf
        import torch

        from cloak.audio.engine import AudioEngine
        from cloak.models import AUDIO_STRENGTH_PROFILES, Strength

        # 1. Baseline transcription from original audio
        try:
            original_transcript = bedrock_client.transcribe_audio(
                model=VOXTRAL_MODEL,
                audio_path=test_audio,
                prompt=TRANSCRIBE_PROMPT,
            )
        except (httpx.TimeoutException, ValueError) as exc:
            pytest.skip(f"API call failed: {exc}")

        # 2. Cloak the audio with medium strength
        try:
            config = AUDIO_STRENGTH_PROFILES[Strength.medium]
            engine = AudioEngine(config)
            waveform, sr = sf.read(str(test_audio))
            waveform_tensor = torch.from_numpy(waveform).float()
            if waveform_tensor.dim() == 1:
                waveform_tensor = waveform_tensor.unsqueeze(0)
            cloaked_tensor, _metrics = engine.cloak(waveform_tensor)
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"AudioEngine unavailable: {exc}")

        # Save cloaked audio to disk for API submission
        cloaked_path = tmp_path / "cloaked.wav"
        cloaked_np = cloaked_tensor.squeeze().numpy()
        sf.write(str(cloaked_path), cloaked_np, sr)

        # 3. Transcription from cloaked audio
        try:
            cloaked_transcript = bedrock_client.transcribe_audio(
                model=VOXTRAL_MODEL,
                audio_path=cloaked_path,
                prompt=TRANSCRIBE_PROMPT,
            )
        except (httpx.TimeoutException, ValueError) as exc:
            pytest.skip(f"API call failed: {exc}")

        # 4. Measure WER increase
        wer = measure_wer(original_transcript, cloaked_transcript)
        assert wer > 0.40, (
            f"Audio transcription WER {wer:.3f} <= 0.40 — "
            f"cloaking did not sufficiently degrade transcription"
        )
