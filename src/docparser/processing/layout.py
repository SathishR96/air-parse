"""Geometry: recover lost content, detect alignment and rebuild columns."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from docparser.core.schemas import HEADINGS, VISUALS, BBox, Category, Element, PageResult
from docparser.ingestion.pdf import RenderedPage
from docparser.processing.textutil import tokens

logger = logging.getLogger(__name__)

_GUTTER = 0.015          # minimum horizontal gap between columns
_BAND_OVERLAP = 0.004    # vertical overlap tolerated between stacked rows
_INDENT_STEP = 0.035     # width of one indentation level
_LEVEL_TOLERANCE = 0.012
_NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)[.)]?\s+\S")


@dataclass
class Column:
    """Elements stacked in one column, with the column's horizontal extent."""

    x0: float
    x1: float
    elements: list[Element]


Block = list[Column]  # one column = normal flow, several = side by side


def _is_background(el: Element) -> bool:
    """Return whether a picture covers so much of the page that it is a backdrop.

    Flow charts found from their shapes are real content at any size.
    """
    return el.category in VISUALS and el.bbox.area >= 0.7 and el.source != "shape_layer"


def absorb_nested(elements: list[Element]) -> list[Element]:
    """Fold elements that lie inside a table or picture into that container.

    Their text is kept as evidence on the container. Containers that cover most of
    the page are treated as backgrounds and absorb nothing.
    """
    containers = [e for e in elements if (e.category in VISUALS and not _is_background(e))
                  or (e.category is Category.TABLE and e.bbox.area < 0.7)]
    kept = []
    for el in elements:
        host = next((c for c in containers if c is not el
                     and el.category is not Category.CAPTION
                     and el.bbox.area < c.bbox.area and el.bbox.overlap(c.bbox) > 0.9), None)
        if host is None:
            kept.append(el)
        elif el.text and el.text not in host.text:
            host.text = f"{host.text}\n{el.text}".strip()
            host.warnings.extend(el.warnings)
    return kept


def recover_missing(elements: list[Element], page: RenderedPage) -> list[Element]:
    """Add embedded text and pictures that Nemotron did not report.

    Only native pages have a text layer to check against. An uncovered run is
    re-added unless its words already appear in the parsed text.
    """
    found: list[Element] = []
    known = tokens("\n".join(e.text for e in elements))
    # A picture covering the page would otherwise "cover" every missing word.
    covers = [e.bbox for e in elements if not _is_background(e)]
    lost = [r for r in page.runs
            if not any(c.contains_center(r.bbox) for c in covers)
            and any(t not in known for t in tokens(r.text))]
    for run in lost:
        last = found[-1] if found else None
        gap = run.bbox.y0 - last.bbox.y1 if last else 1.0
        if last and -last.bbox.height <= gap < 0.012 and abs(run.bbox.x0 - last.bbox.x0) < 0.15:
            same_line = gap < -0.5 * run.bbox.height
            last.text += (" " if same_line else "\n") + run.text
            last.bbox = BBox(x0=min(last.bbox.x0, run.bbox.x0), y0=min(last.bbox.y0, run.bbox.y0),
                             x1=max(last.bbox.x1, run.bbox.x1), y1=max(last.bbox.y1, run.bbox.y1))
        else:
            found.append(Element(id=f"p{page.number}t{len(found) + 1}", order=0,
                                 category=Category.TEXT, bbox=run.bbox, text=run.text,
                                 source="text_layer",
                                 warnings=["missed by Nemotron; recovered from the text layer"]))
    regions = [e.bbox for e in elements if e.category in VISUALS or e.category is Category.TABLE]
    for index, box in enumerate(page.images, 1):
        if 0.003 < box.area < 0.7 and not any(
                box.overlap(r) > 0.5 or r.overlap(box) > 0.5 for r in regions):
            found.append(Element(id=f"p{page.number}i{index}", order=0,
                                 category=Category.PICTURE, bbox=box, source="image_layer",
                                 warnings=["missed by Nemotron; recovered from the PDF"]))
    for el in found:
        el.order = reading_position(el, elements)
    if found:
        logger.warning("Recovered %d elements missed by Nemotron", len(found))
    return sorted(elements + found, key=lambda e: e.order)


def reading_position(new: Element, elements: list[Element]) -> float:
    """Choose a reading position: right after the closest element above it."""
    above = [e for e in elements if e.bbox.y0 <= new.bbox.y0
             and min(e.bbox.x1, new.bbox.x1) > max(e.bbox.x0, new.bbox.x0)]
    if above:
        return max(above, key=lambda e: e.bbox.y0).order + 0.5
    below = [e.order for e in elements if e.bbox.y0 > new.bbox.y0]
    return min(below) - 0.5 if below else len(elements) + new.bbox.y0


def build_blocks(elements: list[Element]) -> list[Block]:
    """Group elements into full-width flow and side-by-side column blocks.

    The page is cut into horizontal bands. Neighbouring bands are merged when the
    model's reading order jumps back and forth between them, because that means the
    text runs down one column before moving to the next.
    """
    headers = [e for e in elements if e.category is Category.PAGE_HEADER]
    footers = [e for e in elements if e.category is Category.PAGE_FOOTER]
    body = [e for e in elements if e not in headers and e not in footers]
    blocks: list[Block] = []
    for part in (headers, body, footers):
        groups: list[list[Element]] = []
        for band in _bands(part):
            while groups and min(e.order for e in band) < max(e.order for e in groups[-1]):
                band = groups.pop() + band
            groups.append(band)
        flow: Column | None = None  # consecutive full-width rows form one flow
        for group in groups:
            columns = _columns(group)
            if len(columns) == 1 and flow:
                flow.elements.extend(columns[0].elements)
                flow.x0, flow.x1 = min(flow.x0, columns[0].x0), max(flow.x1, columns[0].x1)
                continue
            flow = columns[0] if len(columns) == 1 else None
            blocks.append(columns)
    return blocks


def _bands(elements: list[Element]) -> list[list[Element]]:
    """Split elements at the heights that no element crosses."""
    bands: list[list[Element]] = []
    bottom = -1.0
    for el in sorted(elements, key=lambda e: (e.bbox.y0, e.order)):
        if not bands or el.bbox.y0 >= bottom - _BAND_OVERLAP:
            bands.append([])
        bands[-1].append(el)
        bottom = max(bottom, el.bbox.y1)
    return bands


def _columns(group: list[Element]) -> Block:
    """Split a group at the vertical gutters that no element crosses."""
    columns: Block = []
    for el in sorted(group, key=lambda e: e.bbox.x0):
        if columns and el.bbox.x0 < columns[-1].x1 + _GUTTER:
            columns[-1].elements.append(el)
            columns[-1].x1 = max(columns[-1].x1, el.bbox.x1)
        else:
            columns.append(Column(el.bbox.x0, el.bbox.x1, [el]))
    for column in columns:
        column.elements.sort(key=lambda e: e.order)
    return columns


def annotate(elements: list[Element]) -> None:
    """Set the initial alignment, indentation and heading level from geometry."""
    if not elements:
        return
    # Assume symmetric page margins so a lone centred title is recognised as such.
    margin = min(min(e.bbox.x0 for e in elements), 1 - max(e.bbox.x1 for e in elements))
    for block in build_blocks(elements):
        for column in block:
            left, right = (margin, 1 - margin) if len(block) == 1 else (column.x0, column.x1)
            _annotate_column(column.elements, left, right)
    for el in elements:
        if el.category in HEADINGS:
            el.heading_level = heading_level(el)


def _annotate_column(elements: list[Element], left: float, right: float) -> None:
    """Set alignment and indentation for the elements of one column."""
    width = max(right - left, 1e-6)
    levels: list[float] = []
    for x in sorted(e.bbox.x0 for e in elements if e.category is Category.LIST_ITEM):
        if not levels or x - levels[-1] > _LEVEL_TOLERANCE:
            levels.append(x)
    for el in elements:
        if el.category is Category.LIST_ITEM:
            el.indent = min(max(i for i, x in enumerate(levels) if el.bbox.x0 >= x), 4)
            continue
        before, after = (el.bbox.x0 - left) / width, (right - el.bbox.x1) / width
        if before > 0.05 and abs(before - after) < 0.04:
            el.align = "center"
        elif after < 0.03 and before > 0.35:
            el.align = "right"
        elif el.category is Category.TEXT:
            steps = round((el.bbox.x0 - left) / _INDENT_STEP)
            el.indent = steps if steps <= 3 else 0


def heading_level(el: Element) -> int:
    """Derive a heading level from the class and any section numbering."""
    if el.category is Category.TITLE:
        return 1
    match = _NUMBERED.match(el.text.lstrip("#* ").strip())
    return min(match.group(1).count(".") + 2, 6) if match else 2


def link_tables(pages: list[PageResult]) -> None:
    """Mark tables that continue a table from the bottom of the previous page.

    The table must be the first body content of its page, follow a table that ends its
    page, and have the same number of columns.
    """
    outside = (Category.PAGE_HEADER, Category.PAGE_FOOTER, Category.FOOTNOTE)
    for previous, page in zip(pages, pages[1:]):
        above = [e for e in previous.elements if e.category not in outside]
        below = [e for e in page.elements if e.category not in outside]
        if not above or not below:
            continue
        last, first = above[-1], below[0]
        if (last.category is first.category is Category.TABLE and last.data and first.data
                and last.data["columns"] == first.data["columns"]
                and last.bbox.y1 > 0.7 and first.bbox.y0 < 0.3):
            first.continues = last.id
