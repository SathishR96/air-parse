"""Nemotron Parse client: page image in, layout elements out."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from PIL import Image

from docparser.clients.vllm import VllmClient, image_part
from docparser.core.config import Settings
from docparser.core.exceptions import ModelError
from docparser.core.schemas import BBox, Category, Element

logger = logging.getLogger(__name__)

_NUM = r"(\d+(?:\.\d+)?)"
_ELEMENT = re.compile(
    rf"<x_{_NUM}>\s*<y_{_NUM}>(.*?)<x_{_NUM}>\s*<y_{_NUM}>\s*<class_([^>]+)>", re.DOTALL)
_OPEN_TAIL = re.compile(rf"<x_{_NUM}>\s*<y_{_NUM}>(.*)\Z", re.DOTALL)
_SPECIAL = re.compile(r"</?s>|<pad>|<(?:x|y)_[\d.]+>|<class_[^>]+>")


@dataclass
class RawElement:
    """An element exactly as predicted, in canvas-normalised coordinates."""

    label: str
    box: tuple[float, float, float, float]
    text: str


def parse_output(text: str) -> list[RawElement]:
    """Parse Nemotron output, either tagged text or a NIM JSON payload."""
    stripped = text.strip()
    if stripped.startswith(("[", "{")) and not _ELEMENT.search(text):
        return _parse_json(stripped)
    found, end = [], 0
    for match in _ELEMENT.finditer(text):
        x0, y0, body, x1, y1, label = match.groups()
        found.append(RawElement(label, (float(x0), float(y0), float(x1), float(y1)),
                                _SPECIAL.sub("", body).strip()))
        end = match.end()
    # When generation is cut off, the last element has no closing corner. Keep its
    # text and assume that it runs to the bottom of the page.
    tail = _OPEN_TAIL.search(text, end)
    if tail and (body := _SPECIAL.sub("", tail.group(3)).strip()):
        found.append(RawElement("Text", (float(tail.group(1)), float(tail.group(2)), 1.0, 1.0),
                                body))
    return found


def _parse_json(text: str) -> list[RawElement]:
    """Parse ``[{"bbox": {...}, "text": ..., "type": ...}]``, possibly nested."""
    try:
        data: Any = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ModelError(f"Nemotron returned malformed JSON: {exc}") from exc
    while isinstance(data, list) and data and isinstance(data[0], list):
        data = data[0]
    found = []
    try:
        for item in data if isinstance(data, list) else [data]:
            box = item["bbox"]
            if isinstance(box, dict):
                box = [box[k] for k in ("xmin", "ymin", "xmax", "ymax")]
            x0, y0, x1, y1 = (float(v) for v in box)
            found.append(RawElement(item.get("type") or item.get("class") or "Text",
                                    (x0, y0, x1, y1), str(item.get("text") or "").strip()))
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ModelError(f"Unexpected Nemotron JSON structure: {exc!r}") from exc
    return found


class NemotronParser:
    """Extract ordered layout elements from page images."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.client = VllmClient("Nemotron Parse", settings.nemotron_base_url,
                                 settings.nemotron_model,
                                 settings.nemotron_api_key.get_secret_value(),
                                 settings.nemotron_concurrency, settings)

    def _to_canvas(self, image: Image.Image) -> tuple[Image.Image, float, float]:
        """Fit a page on the model canvas; return it and the fractions it occupies."""
        width, height = self._settings.nemotron_canvas_width, self._settings.nemotron_canvas_height
        scale = min(width / image.width, height / image.height)
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        canvas = Image.new("RGB", (width, height), "white")
        canvas.paste(image.resize(size, Image.Resampling.LANCZOS), (0, 0))
        return canvas, size[0] / width, size[1] / height

    async def parse(self, image: Image.Image, page: int) -> tuple[list[Element], str, list[str]]:
        """Parse one page.

        Returns:
            The elements in reading order, the raw model output, and warnings.
        """
        canvas, share_x, share_y = await asyncio.to_thread(self._to_canvas, image)
        content = [{"type": "text", "text": self._settings.nemotron_prompt},
                   await asyncio.to_thread(image_part, canvas)]
        reply = await self.client.chat(
            content, max_tokens=self._settings.nemotron_max_tokens,
            extra_body={"top_k": 1, "repetition_penalty": 1.1, "skip_special_tokens": False})
        warnings = ["Nemotron output was cut off at the token limit"] if reply.truncated else []
        elements: list[Element] = []
        seen: set[tuple[Any, ...]] = set()
        for raw in parse_output(reply.text):
            x0, y0, x1, y1 = raw.box
            if max(raw.box) > 1.5:  # pixel coordinates from an older server
                x0, x1 = x0 / canvas.width, x1 / canvas.width
                y0, y1 = y0 / canvas.height, y1 / canvas.height
            key = (raw.label, raw.box, raw.text)
            if key in seen:  # literal duplicates come from decoding loops
                continue
            seen.add(key)
            elements.append(Element(
                id=f"p{page}e{len(elements) + 1}", order=float(len(elements)),
                category=Category.from_label(raw.label), text=raw.text,
                bbox=BBox.clamped(x0 / share_x, y0 / share_y, x1 / share_x, y1 / share_y)))
        if not elements and reply.text.strip():
            warnings.append("Nemotron output contained no layout tokens; "
                            "check that skip_special_tokens=False is honoured")
        logger.info("Nemotron found %d elements", len(elements))
        return elements, reply.text, warnings
