"""Gemma review of indentation, alignment, headings and paragraph breaks."""

from __future__ import annotations

import json
import logging

from PIL import Image
from pydantic import BaseModel, Field

from docparser.clients.gemma import GemmaClient
from docparser.core.exceptions import ModelError
from docparser.core.schemas import HEADINGS, VISUALS, Align, Category, Element, PageResult

logger = logging.getLogger(__name__)

_BATCH = 40
_SNIPPET = 160
_SENTENCE_END = (".", "!", "?", ":", ";", "\u3002", "\u0964")
_FLOWING = (Category.TEXT, Category.LIST_ITEM)

_PROMPT = """You check the formatting of a parsed document page against its image.
Each element below has an id, a class, a box [x0, y0, x1, y1] (0-1000, origin top-left), its
current formatting and the start and end of its text.

{elements}

Return JSON with one item for every id:
- align: left, center or right, as the element is placed on the page or in its column.
- indent: indentation level, 0 for none. For list items, the nesting level.
- heading_level: 1 (largest) to 6 for Title and Section-header; 0 for all other classes.
- join_previous: true only if this element continues the unfinished sentence of the element
  listed just before it, so that both are one paragraph.
{previous}
Keep the current values unless the image clearly shows that they are wrong."""

_PREVIOUS = """Also return continues_previous_page: true only if the first body text on this page
continues an unfinished paragraph. The previous page ends with: {tail}"""


class ReviewItem(BaseModel):
    """Reviewed formatting of one element."""

    id: str
    align: Align
    indent: int = Field(ge=0, le=6)
    heading_level: int = Field(ge=0, le=6)
    join_previous: bool


class Review(BaseModel):
    """Answer to the review prompt."""

    items: list[ReviewItem]
    continues_previous_page: bool = False


def _snippet(text: str) -> str:
    """Shorten text, keeping its start and end."""
    text = " ".join(text.split())
    half = _SNIPPET // 2
    return text if len(text) <= _SNIPPET else f"{text[:half]} ... {text[-half:]}"


def _unfinished(text: str) -> bool:
    """Return whether text stops without sentence-ending punctuation."""
    text = text.rstrip(" \n\"'*_)\u201d\u2019")
    return bool(text) and not text.endswith(_SENTENCE_END)


class LayoutReviewer:
    """Let Gemma correct formatting without ever letting it rewrite text."""

    def __init__(self, gemma: GemmaClient) -> None:
        self._gemma = gemma

    async def review(self, page: PageResult, image: Image.Image,
                     previous: list[Element] | None) -> None:
        """Review ``page`` in place.

        Args:
            page: Page whose elements already have geometry-based formatting.
            image: The rendered page.
            previous: Elements of the preceding page, if there is one.
        """
        items = [e for e in page.elements
                 if e.text and e.category not in VISUALS and e.category is not Category.TABLE]
        tail = next((e for e in reversed(previous or []) if e.category in _FLOWING), None)
        joins: set[str] = set()
        for start in range(0, len(items), _BATCH):
            batch = items[start:start + _BATCH]
            listing = "\n".join(json.dumps({
                "id": e.id, "class": e.category.value, "box": e.bbox.permille(),
                "align": e.align, "indent": e.indent, "heading_level": e.heading_level or 0,
                "text": _snippet(e.text)}, ensure_ascii=False) for e in batch)
            ask_tail = tail is not None and start == 0
            prompt = _PROMPT.format(
                elements=listing,
                previous=_PREVIOUS.format(tail=json.dumps(_snippet(tail.text), ensure_ascii=False))
                if ask_tail else "")
            try:
                answer = await self._gemma.ask_json(prompt, image, Review)
            except ModelError as exc:
                page.warnings.append(f"layout review failed, kept geometry-based layout: {exc}")
                continue
            known = {e.id: e for e in batch}
            for item in answer.items:
                if el := known.get(item.id):
                    self._apply(el, item)
                    if item.join_previous:
                        joins.add(el.id)
            if ask_tail:
                first = next((e for e in page.elements if e.category in _FLOWING), None)
                page.continues_previous = bool(
                    answer.continues_previous_page and first and _unfinished(tail.text))
        self._join(page, joins)

    @staticmethod
    def _apply(el: Element, item: ReviewItem) -> None:
        """Accept a correction only when the element's box makes it plausible."""
        before, after = el.bbox.x0, 1 - el.bbox.x1
        # Centring is judged on the page here; inside a column geometry has the last word.
        plausible = (item.align == "left"
                     or (item.align == "center" and abs(before - after) < 0.12)
                     or (item.align == "right" and before > after))
        if item.align != el.align:
            if plausible:
                logger.debug("%s align %s -> %s", el.id, el.align, item.align)
                el.align = item.align
            else:
                logger.debug("%s rejected align %s", el.id, item.align)
        if abs(item.indent - el.indent) <= 1 and el.category in _FLOWING:
            el.indent = item.indent
        if el.category in HEADINGS and item.heading_level:
            # Section numbers are stronger evidence than a per-page visual guess.
            numbered = el.heading_level is not None and el.heading_level > 2
            if not numbered:
                el.heading_level = item.heading_level

    @staticmethod
    def _join(page: PageResult, joins: set[str]) -> None:
        """Merge paragraphs that the parser split in the middle of a sentence."""
        merged: list[Element] = []
        for el in page.elements:
            last = merged[-1] if merged else None
            if (last and el.id in joins and el.category is last.category
                    and el.category in _FLOWING and _unfinished(last.text)):
                hyphenated = last.text.endswith("-") and el.text[:1].islower()
                last.text = last.text[:-1] + el.text if hyphenated else f"{last.text} {el.text}"
                # The box stays that of the first part: a union across two columns would
                # cover both and destroy the column layout.
                logger.debug("Joined %s into %s", el.id, last.id)
            else:
                merged.append(el)
        page.elements = merged
