"""Generic async client for an OpenAI-compatible vLLM endpoint."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import ssl
import time
from dataclasses import dataclass
from typing import Any

import openai
from PIL import Image

from docparser.core.config import Settings
from docparser.core.exceptions import ModelError

logger = logging.getLogger(__name__)


def image_part(image: Image.Image) -> dict[str, Any]:
    """Encode an image as a lossless ``image_url`` message part."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}


@dataclass
class Completion:
    """Text returned by a model and whether it was cut short."""

    text: str
    truncated: bool


class VllmClient:
    """OpenAI-compatible client with bounded concurrency, retries and logging."""

    def __init__(self, name: str, base_url: str, model: str, api_key: str,
                 concurrency: int, settings: Settings) -> None:
        self.name = name
        self.model = model
        self._slots = asyncio.Semaphore(concurrency)
        http_client = None
        if settings.ca_bundle:
            context = ssl.create_default_context(cafile=str(settings.ca_bundle))
            http_client = openai.DefaultAsyncHttpxClient(verify=context)
        # The SDK retries connection errors, 408, 409, 429 and 5xx with backoff.
        self._client = openai.AsyncOpenAI(
            base_url=base_url, api_key=api_key, timeout=settings.request_timeout_s,
            max_retries=settings.max_retries, http_client=http_client,
        )

    async def close(self) -> None:
        """Release network connections."""
        await self._client.close()

    async def check(self) -> None:
        """Verify that the endpoint is reachable and serves the configured model."""
        try:
            served = [m.id async for m in self._client.models.list()]
        except openai.OpenAIError as exc:
            raise ModelError(f"{self.name} endpoint {self._client.base_url} failed: {exc}") from exc
        if self.model not in served:
            raise ModelError(f"{self.name} endpoint serves {served}, not '{self.model}'")

    async def chat(self, content: list[dict[str, Any]], *, max_tokens: int,
                   extra_body: dict[str, Any], **kwargs: Any) -> Completion:
        """Send one greedy chat request.

        Raises:
            ModelError: If the request still fails after all retries.
        """
        async with self._slots:
            started = time.perf_counter()
            try:
                response = await self._client.chat.completions.create(
                    model=self.model, messages=[{"role": "user", "content": content}],
                    temperature=0.0, max_tokens=max_tokens, extra_body=extra_body, **kwargs,
                )
            except openai.OpenAIError as exc:
                raise ModelError(f"{self.name} request failed: {exc}") from exc
        if not response.choices:
            raise ModelError(f"{self.name} returned no choices")
        choice = response.choices[0]
        text = choice.message.content or ""
        if not text and choice.message.tool_calls:  # NIM containers answer with a tool call
            text = choice.message.tool_calls[0].function.arguments
        logger.debug("%s answered in %.1fs (%s, usage=%s)", self.name,
                     time.perf_counter() - started, choice.finish_reason, response.usage)
        return Completion(text, choice.finish_reason == "length")
