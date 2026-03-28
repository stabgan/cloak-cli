"""Bedrock-compatible OpenAI proxy client for effectiveness testing."""

from __future__ import annotations

import base64
import json
import mimetypes
from pathlib import Path
from typing import Any

import httpx


class BedrockClient:
    """Thin wrapper around a Bedrock-compatible OpenAI chat completions proxy.

    Handles authentication, multimodal message formatting, timeouts,
    and per-call cost tracking.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        models: dict[str, str] | None = None,
        pricing: dict[str, dict[str, float]] | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.models = models or {}
        self.pricing = pricing or {}
        self._client = httpx.Client(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=timeout,
        )
        self._cost_records: list[dict[str, Any]] = []

    @classmethod
    def from_credentials_file(cls, path: str | Path) -> BedrockClient:
        """Load credentials, model mappings, and pricing from *api_credentials.json*.

        Expected JSON structure::

            {
              "bedrock_proxy": {"base_url": "...", "api_key": "..."},
              "models": {"gemma_3_27b": "google.gemma-3-27b-it", ...},
              "pricing_us_west_2": {"gemma_3_27b": {"input": 0.23, "output": 0.38}, ...}
            }
        """
        path = Path(path)
        data = json.loads(path.read_text())

        proxy = data["bedrock_proxy"]
        base_url = proxy["base_url"]
        api_key = proxy["api_key"]
        models = data.get("models", {})
        pricing = data.get("pricing_us_west_2", {})

        return cls(
            base_url=base_url,
            api_key=api_key,
            models=models,
            pricing=pricing,
        )

    # ------------------------------------------------------------------
    # API methods
    # ------------------------------------------------------------------

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> str:
        """Send a chat completion request and return the assistant content string.

        Raises:
            httpx.TimeoutException: on request timeout.
            ValueError: on non-2xx response or missing content.
        """
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        response = self._client.post("/chat/completions", json=payload)

        if response.status_code != 200:
            raise ValueError(
                f"API error {response.status_code}: {response.text}"
            )

        body = response.json()
        content = body["choices"][0]["message"]["content"]

        # Track cost estimate
        usage = body.get("usage", {})
        self._record_cost(model, usage)

        return content

    def describe_image(
        self,
        model: str,
        image_path: str | Path,
        prompt: str,
    ) -> str:
        """Encode an image as base64 and send to a vision model.

        Returns the assistant's description string.
        """
        image_path = Path(image_path)
        image_bytes = image_path.read_bytes()
        b64 = base64.b64encode(image_bytes).decode("ascii")

        mime = mimetypes.guess_type(str(image_path))[0] or "image/png"
        data_url = f"data:{mime};base64,{b64}"

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ]
        return self.chat(model, messages)

    def transcribe_audio(
        self,
        model: str,
        audio_path: str | Path,
        prompt: str,
    ) -> str:
        """Encode audio as base64 and send to an audio-capable model.

        Returns the assistant's transcription string.
        """
        audio_path = Path(audio_path)
        audio_bytes = audio_path.read_bytes()
        b64 = base64.b64encode(audio_bytes).decode("ascii")

        mime = mimetypes.guess_type(str(audio_path))[0] or "audio/wav"
        data_url = f"data:{mime};base64,{b64}"

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "audio_url", "audio_url": {"url": data_url}},
                ],
            }
        ]
        return self.chat(model, messages)

    # ------------------------------------------------------------------
    # Cost tracking
    # ------------------------------------------------------------------

    @property
    def total_cost_estimate(self) -> float:
        """Accumulated estimated cost (USD) across all API calls."""
        return sum(r["cost"] for r in self._cost_records)

    def _record_cost(self, model: str, usage: dict[str, Any]) -> None:
        """Estimate and record cost for a single API call."""
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)

        # Resolve model alias → pricing key
        pricing_key = self._resolve_pricing_key(model)
        rates = self.pricing.get(pricing_key, {})
        input_rate = rates.get("input", 0.0)
        output_rate = rates.get("output", 0.0)

        cost = (prompt_tokens * input_rate + completion_tokens * output_rate) / 1_000_000

        self._cost_records.append({
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cost": cost,
        })

    def _resolve_pricing_key(self, model: str) -> str:
        """Map a full model ID back to its pricing key (e.g. 'gemma_3_27b')."""
        # Check if model is already a pricing key
        if model in self.pricing:
            return model
        # Reverse-lookup: model ID → alias
        for alias, model_id in self.models.items():
            if model_id == model:
                return alias
        return model
