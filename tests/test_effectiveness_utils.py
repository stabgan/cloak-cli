"""Unit tests for effectiveness testing utilities — BedrockClient and metrics."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from tests.effectiveness.bedrock_client import BedrockClient
from tests.effectiveness.metrics import measure_wer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_response(content: str = "mock response", usage: dict | None = None) -> MagicMock:
    """Build a mock httpx.Response with the given content and usage."""
    resp = MagicMock()
    resp.status_code = 200
    body: dict = {
        "choices": [{"message": {"content": content}}],
    }
    if usage is not None:
        body["usage"] = usage
    resp.json.return_value = body
    return resp


CREDENTIALS_PATH = Path(__file__).resolve().parent.parent.parent / "api_credentials.json"


# ===================================================================
# Task 30.3 — BedrockClient tests
# ===================================================================


class TestBedrockClientFromCredentials:
    """Test from_credentials_file parses api_credentials.json correctly."""

    def test_loads_base_url_and_api_key(self):
        client = BedrockClient.from_credentials_file(CREDENTIALS_PATH)
        data = json.loads(CREDENTIALS_PATH.read_text())

        assert client.base_url == data["bedrock_proxy"]["base_url"].rstrip("/")
        assert client.api_key == data["bedrock_proxy"]["api_key"]

    def test_loads_models_and_pricing(self):
        client = BedrockClient.from_credentials_file(CREDENTIALS_PATH)
        data = json.loads(CREDENTIALS_PATH.read_text())

        assert client.models == data["models"]
        assert client.pricing == data["pricing_us_west_2"]

    def test_models_contains_expected_keys(self):
        client = BedrockClient.from_credentials_file(CREDENTIALS_PATH)
        for key in ("gemma_3_27b", "qwen3_vl_235b", "voxtral_small"):
            assert key in client.models


class TestBedrockClientDescribeImage:
    """Test describe_image produces correct base64-encoded multimodal message."""

    def test_message_structure(self, tmp_path: Path):
        # Create a tiny 1×1 red PNG
        png_path = tmp_path / "test.png"
        _write_tiny_png(png_path)

        client = BedrockClient(
            base_url="http://localhost",
            api_key="test-key",
        )
        client._client.post = MagicMock(return_value=_make_mock_response())

        client.describe_image("some-model", png_path, "Describe this image")

        # Inspect the payload sent to the mock
        call_kwargs = client._client.post.call_args
        payload = call_kwargs.kwargs.get("json") or call_kwargs[1]["json"]
        messages = payload["messages"]

        assert len(messages) == 1
        content_parts = messages[0]["content"]
        assert len(content_parts) == 2

        # First part is the text prompt
        assert content_parts[0]["type"] == "text"
        assert content_parts[0]["text"] == "Describe this image"

        # Second part is the base64 image
        assert content_parts[1]["type"] == "image_url"
        data_url = content_parts[1]["image_url"]["url"]
        assert data_url.startswith("data:image/png;base64,")

        # Verify the base64 decodes to the original file bytes
        b64_data = data_url.split(",", 1)[1]
        decoded = base64.b64decode(b64_data)
        assert decoded == png_path.read_bytes()


class TestBedrockClientTranscribeAudio:
    """Test transcribe_audio produces correct base64-encoded message structure."""

    def test_message_structure(self, tmp_path: Path):
        # Create a tiny WAV-like file
        wav_path = tmp_path / "test.wav"
        wav_path.write_bytes(b"RIFF" + b"\x00" * 40)  # minimal WAV header stub

        client = BedrockClient(
            base_url="http://localhost",
            api_key="test-key",
        )
        client._client.post = MagicMock(return_value=_make_mock_response())

        client.transcribe_audio("some-model", wav_path, "Transcribe this audio")

        call_kwargs = client._client.post.call_args
        payload = call_kwargs.kwargs.get("json") or call_kwargs[1]["json"]
        messages = payload["messages"]

        assert len(messages) == 1
        content_parts = messages[0]["content"]
        assert len(content_parts) == 2

        # First part is the text prompt
        assert content_parts[0]["type"] == "text"
        assert content_parts[0]["text"] == "Transcribe this audio"

        # Second part is the base64 audio
        assert content_parts[1]["type"] == "audio_url"
        data_url = content_parts[1]["audio_url"]["url"]
        assert data_url.startswith("data:")
        assert ";base64," in data_url

        # Verify the base64 decodes to the original file bytes
        b64_data = data_url.split(",", 1)[1]
        decoded = base64.b64decode(b64_data)
        assert decoded == wav_path.read_bytes()


class TestBedrockClientCostTracking:
    """Test cost tracking accumulates correctly across multiple calls."""

    def test_cost_accumulates_across_calls(self):
        client = BedrockClient(
            base_url="http://localhost",
            api_key="test-key",
            models={"gemma_3_27b": "google.gemma-3-27b-it"},
            pricing={"gemma_3_27b": {"input": 0.23, "output": 0.38}},
        )

        # Mock two API calls with different usage
        responses = [
            _make_mock_response("resp1", {"prompt_tokens": 1000, "completion_tokens": 500}),
            _make_mock_response("resp2", {"prompt_tokens": 2000, "completion_tokens": 1000}),
        ]
        client._client.post = MagicMock(side_effect=responses)

        assert client.total_cost_estimate == 0.0

        client.chat("google.gemma-3-27b-it", [{"role": "user", "content": "hi"}])
        client.chat("google.gemma-3-27b-it", [{"role": "user", "content": "hello"}])

        # Call 1: (1000 * 0.23 + 500 * 0.38) / 1_000_000 = 0.00042
        # Call 2: (2000 * 0.23 + 1000 * 0.38) / 1_000_000 = 0.00084
        expected = (1000 * 0.23 + 500 * 0.38) / 1_000_000 + \
                   (2000 * 0.23 + 1000 * 0.38) / 1_000_000
        assert client.total_cost_estimate == pytest.approx(expected)

    def test_cost_zero_when_no_pricing(self):
        client = BedrockClient(
            base_url="http://localhost",
            api_key="test-key",
        )
        client._client.post = MagicMock(
            return_value=_make_mock_response("resp", {"prompt_tokens": 500, "completion_tokens": 200})
        )
        client.chat("unknown-model", [{"role": "user", "content": "hi"}])
        assert client.total_cost_estimate == 0.0


class TestBedrockClientTimeout:
    """Test timeout configuration is set on httpx client."""

    def test_default_timeout(self):
        with patch("tests.effectiveness.bedrock_client.httpx.Client") as mock_cls:
            mock_cls.return_value = MagicMock()
            BedrockClient(base_url="http://localhost", api_key="key")
            _, kwargs = mock_cls.call_args
            assert kwargs["timeout"] == 30.0

    def test_custom_timeout(self):
        with patch("tests.effectiveness.bedrock_client.httpx.Client") as mock_cls:
            mock_cls.return_value = MagicMock()
            BedrockClient(base_url="http://localhost", api_key="key", timeout=60.0)
            _, kwargs = mock_cls.call_args
            assert kwargs["timeout"] == 60.0


# ===================================================================
# Task 30.4 — Measurement utility tests
# ===================================================================


class TestMeasureWer:
    """Test measure_wer returns correct Word Error Rate values."""

    def test_identical_strings_return_zero(self):
        assert measure_wer("hello world", "hello world") == 0.0

    def test_identical_after_normalisation(self):
        assert measure_wer("Hello, World!", "hello world") == 0.0

    def test_known_substitution(self):
        # "the cat sat" vs "the dog sat" → 1 substitution out of 3 words
        wer = measure_wer("the cat sat", "the dog sat")
        assert wer == pytest.approx(1 / 3)

    def test_known_insertion(self):
        # "the cat" vs "the big cat" → 1 insertion out of 2 ref words
        wer = measure_wer("the cat", "the big cat")
        assert wer == pytest.approx(1 / 2)

    def test_known_deletion(self):
        # "the big cat" vs "the cat" → 1 deletion out of 3 ref words
        wer = measure_wer("the big cat", "the cat")
        assert wer == pytest.approx(1 / 3)

    def test_completely_different(self):
        # "a b c" vs "x y z" → 3 substitutions out of 3 words
        wer = measure_wer("a b c", "x y z")
        assert wer == pytest.approx(1.0)

    def test_empty_reference_empty_hypothesis(self):
        assert measure_wer("", "") == 0.0


class TestMeasureSemanticSimilarity:
    """Test measure_semantic_similarity using SBERT model."""

    @pytest.mark.slow
    def test_identical_strings_near_one(self):
        from tests.effectiveness.metrics import measure_semantic_similarity

        sim = measure_semantic_similarity(
            "The quick brown fox jumps over the lazy dog.",
            "The quick brown fox jumps over the lazy dog.",
        )
        assert sim > 0.99

    @pytest.mark.slow
    def test_unrelated_strings_lower_similarity(self):
        from tests.effectiveness.metrics import measure_semantic_similarity

        sim = measure_semantic_similarity(
            "The quick brown fox jumps over the lazy dog.",
            "Quantum computing uses qubits for parallel computation.",
        )
        assert sim < 0.5


# ---------------------------------------------------------------------------
# Tiny file helpers
# ---------------------------------------------------------------------------

def _write_tiny_png(path: Path) -> None:
    """Write a minimal valid 1×1 red PNG file."""
    try:
        from PIL import Image
        img = Image.new("RGB", (1, 1), color=(255, 0, 0))
        img.save(path, format="PNG")
    except ImportError:
        # Fallback: write a hand-crafted minimal PNG
        import struct
        import zlib

        def _chunk(chunk_type: bytes, data: bytes) -> bytes:
            c = chunk_type + data
            crc = zlib.crc32(c) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + c + struct.pack(">I", crc)

        signature = b"\x89PNG\r\n\x1a\n"
        ihdr_data = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
        ihdr = _chunk(b"IHDR", ihdr_data)
        raw_row = b"\x00\xff\x00\x00"  # filter byte + RGB
        idat = _chunk(b"IDAT", zlib.compress(raw_row))
        iend = _chunk(b"IEND", b"")
        path.write_bytes(signature + ihdr + idat + iend)
