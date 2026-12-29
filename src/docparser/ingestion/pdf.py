"""Read PDF pages as images plus their embedded text and pictures."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image

from docparser.core.config import Settings
from docparser.core.exceptions import DocumentError
from docparser.core.schemas import BBox, TextRun

_PDFIUM_LOCK = threading.RLock()  # PDFium is not thread-safe
_MIN_NATIVE_CHARS = 20
_FULL_PAGE_IMAGE = 0.8


@dataclass
class RenderedPage:
    """A rasterised page with the text and pictures embedded in the PDF."""

    number: int
    image: Image.Image
    kind: Literal["native", "scanned"]
    runs: list[TextRun] = field(default_factory=list)
    images: list[BBox] = field(default_factory=list)
    shapes: list[BBox] = field(default_factory=list)

    def runs_in(self, bbox: BBox) -> list[TextRun]:
        """Return the text-layer runs whose centre lies inside ``bbox``."""
        return [r for r in self.runs if bbox.contains_center(r.bbox)]


class PdfSource:
    """Thread-safe reader over one PDF. Use as a context manager."""

    def __init__(self, path: Path, settings: Settings) -> None:
        self._settings = settings
        try:
            with _PDFIUM_LOCK:
                self._pdf = pdfium.PdfDocument(path)
                self.page_count = len(self._pdf)
        except pdfium.PdfiumError as exc:
            raise DocumentError(f"Cannot open {path.name} (encrypted or corrupt?): {exc}") from exc

    def __enter__(self) -> "PdfSource":
        return self

    def __exit__(self, *_: object) -> None:
        with _PDFIUM_LOCK:
            self._pdf.close()

    def load(self, number: int) -> RenderedPage:
        """Render page ``number`` (1-based) and read its embedded content."""
        with _PDFIUM_LOCK:
            page = self._pdf[number - 1]
            try:
                scale = self._settings.render_dpi / 72
                scale = min(scale, self._settings.max_render_side / max(page.get_size()))
                bitmap = page.render(scale=scale)
                image = bitmap.to_pil().convert("RGB")
                converter = bitmap.get_posconv(page)

                def to_bbox(rect: tuple[float, float, float, float]) -> BBox:
                    ax, ay = converter.to_bitmap(rect[0], rect[1])
                    bx, by = converter.to_bitmap(rect[2], rect[3])
                    return BBox.clamped(ax / image.width, ay / image.height,
                                        bx / image.width, by / image.height)

                runs = self._read_text(page, to_bbox)
                images = [
                    to_bbox(obj.get_bounds())
                    for obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE], max_depth=1)
                ]
                shapes = [
                    to_bbox(obj.get_bounds())
                    for obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_PATH], max_depth=1)
                ]
                hidden_text = any(
                    pdfium_c.FPDFTextObj_GetTextRenderMode(obj)
                    == pdfium_c.FPDF_TEXTRENDERMODE_INVISIBLE
                    for obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_TEXT], max_depth=2)
                )
            finally:
                page.close()
        kind = self._classify(runs, images, hidden_text)
        return RenderedPage(number, image, kind, runs if kind == "native" else [], images,
                            shapes)

    @staticmethod
    def _read_text(page: pdfium.PdfPage, to_bbox) -> list[TextRun]:
        """Read text-layer runs with their page-normalised boxes."""
        textpage = page.get_textpage()
        try:
            runs = []
            for index in range(textpage.count_rects()):
                rect = textpage.get_rect(index)
                text = " ".join(textpage.get_text_bounded(*rect).split())
                if text:
                    runs.append(TextRun(bbox=to_bbox(rect), text=text))
            return runs
        finally:
            textpage.close()

    @staticmethod
    def _classify(runs: list[TextRun], images: list[BBox],
                  hidden_text: bool) -> Literal["native", "scanned"]:
        """Decide whether the text layer can be trusted as ground truth.

        Text recovered by an earlier OCR pass, and layers full of unmapped glyphs,
        are not reliable enough to check the models against.
        """
        text = "".join(r.text for r in runs)
        bad = sum(c == "\ufffd" or "\ue000" <= c <= "\uf8ff" or ord(c) < 32 for c in text)
        if len(text) < _MIN_NATIVE_CHARS or bad / len(text) > 0.1:
            return "scanned"
        # OCR tools add invisible text over the scan. Visible text on top of a large
        # picture is an ordinary slide or cover page.
        full_page = any(b.area > _FULL_PAGE_IMAGE for b in images)
        return "scanned" if full_page and hidden_text else "native"
