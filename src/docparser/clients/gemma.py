"""Gemma client for free-text and schema-constrained questions about images."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, TypeVar

from PIL import Image
from pydantic import BaseModel, ValidationError

from docparser.clients.vllm import Completion, VllmClient, image_part
from docparser.core.config import Settings
from docparser.core.exceptions import ModelError


logger = logging.getLogger(__name__)
SchemaT = TypeVar("SchemaT", bound=BaseModel)


class GemmaClient(VllmClient):
    """Gemma client that returns validated Pydantic objects or plain text."""

    def __init__(self, settings: Settings) -> None:
        super().__init__("Gemma", settings.gemma_base_url, settings.gemma_model,
                         settings.gemma_api_key.get_secret_value(),
                         settings.gemma_concurrency, settings)
        self._max_tokens = settings.gemma_max_tokens
        self._extra: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": False}}
        if settings.gemma_max_soft_tokens:
            self._extra["mm_processor_kwargs"] = {
                "max_soft_tokens": settings.gemma_max_soft_tokens}

    async def ask(self, prompt: str, image: Image.Image) -> Completion:
        """Ask a free-text question about an image."""
        content = [await asyncio.to_thread(image_part, image), {"type": "text", "text": prompt}]
        return await self.chat(content, max_tokens=self._max_tokens, extra_body=self._extra)

    async def ask_json(self, prompt: str, image: Image.Image, schema: type[SchemaT]) -> SchemaT:
        """Ask for an answer constrained to ``schema``, retrying once if invalid."""
        content = [await asyncio.to_thread(image_part, image), {"type": "text", "text": prompt}]
        response_format = {"type": "json_schema", "json_schema": {
            "name": schema.__name__, "schema": schema.model_json_schema()}}
        error = ""
        for attempt in range(2):
            # A repetition penalty on the retry breaks the loops greedy decoding can enter.
            extra = self._extra | ({"repetition_penalty": 1.1} if attempt else {})
            reply = await self.chat(content, max_tokens=self._max_tokens, extra_body=extra,
                                    response_format=response_format)
            start, end = reply.text.find("{"), reply.text.rfind("}")
            try:
                return schema.model_validate_json(reply.text[start:end + 1])
            except ValidationError as exc:
                error = f"{exc.error_count()} validation errors, truncated={reply.truncated}"
                logger.warning("Gemma returned invalid %s: %s", schema.__name__, error)
        raise ModelError(f"Gemma could not produce a valid {schema.__name__}: {error}")
