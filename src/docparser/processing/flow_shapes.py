"""Find flow charts that were drawn with native shapes.

Word and PowerPoint flow charts reach the PDF as loose vector shapes, and Nemotron
may report each box as separate text. Boxes with text that are joined by connector
lines are grouped here into one picture, so the arrows can be interpreted.
"""

from __future__ import annotations

import logging

from docparser.core.schemas import VISUALS, BBox, Category, Element
from docparser.ingestion.pdf import RenderedPage
from docparser.processing.layout import reading_position

logger = logging.getLogger(__name__)

_MAX_SHAPES = 5000       # beyond this the page is a map or technical drawing
_MAX_BOXES = 150
_MIN_BOX = (0.03, 0.012)
_MAX_BOX_AREA = 0.25
_REACH = 0.02            # distance bridged by an arrow head
_MIN_GAP = 0.008         # table cells abut, flow chart boxes do not
_MIN_BOXES = 3
_MIN_LINKS = 2


def group_flowcharts(elements: list[Element], page: RenderedPage) -> list[Element]:
    """Add one picture element for every flow chart Nemotron did not report.

    Text elements inside the new pictures are left in place; ``absorb_nested``
    folds them in afterwards.
    """
    added: list[Element] = []
    for region in find_flowcharts(page):
        if any(_same_region(region, e.bbox) for e in elements if e.category in VISUALS) or any(
                region.overlap(e.bbox) > 0.3 or e.bbox.overlap(region) > 0.3
                for e in elements if e.category is Category.TABLE):
            continue
        new = Element(id=f"p{page.number}f{len(added) + 1}", order=0,
                      category=Category.PICTURE, bbox=region, source="shape_layer")
        inside = [e.order for e in elements if e.bbox.overlap(region) > 0.9]
        new.order = min(inside) if inside else reading_position(new, elements)
        added.append(new)
    if added:
        logger.info("Found %d flow charts drawn with native shapes", len(added))
    return sorted(elements + added, key=lambda e: e.order)


def _same_region(region: BBox, other: BBox) -> bool:
    """Return whether an existing picture already covers most of the region."""
    return region.overlap(other) > 0.6 and other.area < 0.9


def find_flowcharts(page: RenderedPage) -> list[BBox]:
    """Return the regions where at least three text boxes are linked by lines."""
    if not page.runs or not _MIN_BOXES <= len(page.shapes) <= _MAX_SHAPES:
        return []
    shapes = _collapse([s for s in page.shapes if s.area < 0.9])
    boxes = _text_boxes(shapes, page)
    if not _MIN_BOXES <= len(boxes) <= _MAX_BOXES:
        return []
    lines = [s for s in shapes if s not in boxes
             and not any(b.contains_center(s, margin=0) for b in boxes)]

    group = list(range(len(boxes)))

    def root(index: int) -> int:
        while group[index] != index:
            index = group[index]
        return index

    links: list[tuple[BBox, int]] = []
    for line in lines:
        ends = _linked_boxes(line, boxes)
        if ends:
            links.append((line, ends[0]))
            for other in ends[1:]:
                group[root(other)] = root(ends[0])

    regions = []
    for key in {root(i) for i in range(len(boxes))}:
        members = [b for i, b in enumerate(boxes) if root(i) == key]
        joined = [line for line, end in links if root(end) == key]
        if len(members) < _MIN_BOXES or len(joined) < _MIN_LINKS:
            continue
        # Return arrows run around the outside, so include every line touching two boxes.
        loops = [s for s in lines if sum(_gap(s, b) <= _REACH for b in members) >= 2
                 and s.width < 0.9 and s.height < 0.9]
        regions.append(_union(members + joined + loops))
    return sorted(regions, key=lambda r: (r.y0, r.x0))


def _collapse(shapes: list[BBox]) -> list[BBox]:
    """Merge the fill, the outline and the gradient strips of each shape."""
    kept: list[BBox] = []
    for shape in sorted(shapes, key=lambda s: s.area, reverse=True):
        duplicate = shape.area > 0 and any(
            shape.overlap(k) > 0.9 and (abs(shape.width - k.width) < 0.01
                                        or abs(shape.height - k.height) < 0.01)
            and min(shape.width, shape.height) > 0.01 for k in kept)
        if not duplicate and shape not in kept:
            kept.append(shape)
    return kept


def _text_boxes(shapes: list[BBox], page: RenderedPage) -> list[BBox]:
    """Return box-sized shapes that hold text, without frames around other boxes."""
    boxes = [s for s in shapes
             if s.width >= _MIN_BOX[0] and s.height >= _MIN_BOX[1] and s.area <= _MAX_BOX_AREA
             and any(s.contains_center(r.bbox, margin=0) for r in page.runs)]
    return [b for b in boxes if sum(o.overlap(b) > 0.9 for o in boxes if o is not b) < 2]


def _linked_boxes(line: BBox, boxes: list[BBox]) -> list[int]:
    """Return the boxes joined by a line, or nothing if it is not a connector.

    A line that runs along most of a box side is a border or an underline.
    """
    touched = [i for i, b in enumerate(boxes) if _gap(line, b) <= _REACH]
    if len(touched) < 2:
        return []
    for index in touched:
        box = boxes[index]
        along_x = min(line.x1, box.x1) - max(line.x0, box.x0)
        along_y = min(line.y1, box.y1) - max(line.y0, box.y0)
        if along_x > 0.7 * box.width or along_y > 0.7 * box.height:
            return []
    if all(_gap(boxes[a], boxes[b]) < _MIN_GAP
           for n, a in enumerate(touched) for b in touched[n + 1:]):
        return []
    return touched


def _gap(a: BBox, b: BBox) -> float:
    """Return the larger of the horizontal and vertical distances between boxes."""
    return max(a.x0 - b.x1, b.x0 - a.x1, a.y0 - b.y1, b.y0 - a.y1, 0.0)


def _union(boxes: list[BBox]) -> BBox:
    """Return the smallest box around all given boxes."""
    return BBox(x0=min(b.x0 for b in boxes), y0=min(b.y0 for b in boxes),
                x1=max(b.x1 for b in boxes), y1=max(b.y1 for b in boxes))
