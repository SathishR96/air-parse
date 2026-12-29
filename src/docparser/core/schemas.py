"""Data structures shared by the pipeline stages."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Align = Literal["left", "center", "right"]


class Category(str, Enum):
    """Layout classes predicted by Nemotron Parse."""

    TITLE = "Title"
    SECTION = "Section-header"
    TEXT = "Text"
    LIST_ITEM = "List-item"
    TOC = "TOC"
    BIBLIOGRAPHY = "Bibliography"
    FOOTNOTE = "Footnote"
    PAGE_HEADER = "Page-header"
    PAGE_FOOTER = "Page-footer"
    CAPTION = "Caption"
    FORMULA = "Formula"
    TABLE = "Table"
    PICTURE = "Picture"
    CHART = "Chart"

    @classmethod
    def from_label(cls, label: str) -> "Category":
        """Map a raw label to a category; unknown labels become ``TEXT``."""
        key = label.strip().lower().replace("_", "-").replace(" ", "-")
        for member in cls:
            if member.value.lower() == key:
                return member
        aliases = {"figure": cls.PICTURE, "image": cls.PICTURE, "header": cls.PAGE_HEADER,
                   "footer": cls.PAGE_FOOTER, "table-of-contents": cls.TOC}
        return aliases.get(key, cls.TEXT)


VISUALS = frozenset({Category.PICTURE, Category.CHART})
HEADINGS = frozenset({Category.TITLE, Category.SECTION})


class BBox(BaseModel):
    """Rectangle in page coordinates normalised to 0..1, origin top-left."""

    model_config = ConfigDict(frozen=True)

    x0: float
    y0: float
    x1: float
    y1: float

    @classmethod
    def clamped(cls, x0: float, y0: float, x1: float, y1: float) -> "BBox":
        """Build a box with ordered corners clipped to the page."""
        xs = sorted(min(max(v, 0.0), 1.0) for v in (x0, x1))
        ys = sorted(min(max(v, 0.0), 1.0) for v in (y0, y1))
        return cls(x0=xs[0], y0=ys[0], x1=xs[1], y1=ys[1])

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return self.width * self.height

    def overlap(self, other: "BBox") -> float:
        """Return the fraction of *this* box that is covered by ``other``."""
        w = min(self.x1, other.x1) - max(self.x0, other.x0)
        h = min(self.y1, other.y1) - max(self.y0, other.y0)
        if w <= 0 or h <= 0 or self.area <= 0:
            return 0.0
        return w * h / self.area

    def contains_center(self, other: "BBox", margin: float = 0.004) -> bool:
        """Return whether the centre of ``other`` lies in this (padded) box."""
        cx, cy = (other.x0 + other.x1) / 2, (other.y0 + other.y1) / 2
        return (self.x0 - margin <= cx <= self.x1 + margin
                and self.y0 - margin <= cy <= self.y1 + margin)

    def permille(self) -> list[int]:
        """Return ``[x0, y0, x1, y1]`` scaled to 0..1000 for prompts and comments."""
        return [round(v * 1000) for v in (self.x0, self.y0, self.x1, self.y1)]


class TextRun(BaseModel):
    """A run of text taken from the PDF text layer."""

    bbox: BBox
    text: str


class Element(BaseModel):
    """One layout element and everything later stages learn about it."""

    id: str
    order: float
    category: Category
    bbox: BBox
    text: str = ""
    source: Literal["nemotron", "text_layer", "image_layer", "shape_layer",
                    "fallback"] = "nemotron"
    # Formatting, set from geometry and then reviewed by Gemma
    align: Align = "left"
    indent: int = 0
    heading_level: int | None = None
    # Results of table and image handling
    content: str | None = None
    content_source: str | None = None
    kind: str | None = None
    asset: str | None = None
    data: dict[str, Any] | None = None  # machine-readable form of ``content``
    caption: str | None = None
    continues: str | None = None  # id of the table on the previous page this one extends
    warnings: list[str] = Field(default_factory=list)


class PageResult(BaseModel):
    """Everything extracted from a single page."""

    number: int
    width_px: int
    height_px: int
    kind: Literal["native", "scanned"]
    elements: list[Element] = Field(default_factory=list)
    continues_previous: bool = False
    warnings: list[str] = Field(default_factory=list)
    markdown: str = ""


class DocumentResult(BaseModel):
    """Result of parsing one document."""

    source: str
    output_dir: str
    pages: list[PageResult] = Field(default_factory=list)

    @property
    def warnings(self) -> list[str]:
        """Return every page and element warning, prefixed with its location."""
        found: list[str] = []
        for page in self.pages:
            found += [f"page {page.number}: {w}" for w in page.warnings]
            for el in page.elements:
                found += [f"page {page.number} {el.id}: {w}" for w in el.warnings]
        return found
