"""Unit tests for the flow_shapes module."""

import unittest

from PIL import Image

from docparser.core.schemas import BBox, Category, TextRun
from docparser.ingestion.pdf import RenderedPage
from docparser.processing.flow_shapes import find_flowcharts, group_flowcharts
from docparser.processing.layout import absorb_nested
from tests.helpers import el


def box(x0, y0, x1, y1):
    return BBox(x0=x0, y0=y0, x1=x1, y1=y1)


def page(boxes, lines):
    """Build a native page with one word in the middle of every box."""
    runs = [TextRun(text=f"w{i}", bbox=box((b.x0 + b.x1) / 2 - .01, (b.y0 + b.y1) / 2 - .005,
                                           (b.x0 + b.x1) / 2 + .01, (b.y0 + b.y1) / 2 + .005))
            for i, b in enumerate(boxes)]
    return RenderedPage(1, Image.new("RGB", (10, 10)), "native", runs, [], boxes + lines)


STEPS = [box(.4, .1, .6, .2), box(.4, .3, .6, .4), box(.4, .5, .6, .6)]
ARROWS = [box(.5, .2, .5, .29), box(.5, .4, .5, .49)]


class FlowShapes(unittest.TestCase):
    def test_vertical_flow_with_return_arrow(self):
        loop = box(.3, .15, .4, .55)
        self.assertEqual(find_flowcharts(page(STEPS, [*ARROWS, loop])), [box(.3, .1, .6, .6)])

    def test_branches_with_elbow_connectors(self):
        boxes = [box(.4, .1, .6, .2), box(.1, .4, .3, .5), box(.7, .4, .9, .5)]
        lines = [box(.2, .2, .5, .4), box(.5, .2, .8, .4)]
        self.assertEqual(find_flowcharts(page(boxes, lines)), [box(.1, .1, .9, .5)])

    def test_table_grid_is_not_a_flowchart(self):
        cells = [box(.1 + .2 * c, .1 + .05 * r, .3 + .2 * c, .15 + .05 * r)
                 for r in range(4) for c in range(3)]
        borders = [box(c.x0, c.y1, c.x1, c.y1) for c in cells]
        borders += [box(c.x1, c.y0, c.x1, c.y1) for c in cells]
        self.assertEqual(find_flowcharts(page(cells, borders)), [])

    def test_unconnected_or_underlined_cards_are_not_a_flowchart(self):
        cards = [box(.1, .1, .3, .3), box(.4, .1, .6, .3), box(.7, .1, .9, .3)]
        self.assertEqual(find_flowcharts(page(cards, [])), [])
        rules = [box(.1, .31, .9, .31), box(.1, .09, .9, .09)]
        self.assertEqual(find_flowcharts(page(cards, rules)), [])

    def test_grouping_replaces_the_separate_texts(self):
        texts = [el("h", Category.SECTION, (.1, .02, .5, .05), "Process", 0),
                 *(el(f"t{i}", Category.TEXT, (b.x0 + .02, b.y0 + .02, b.x1 - .02, b.y1 - .02),
                      f"w{i}", i + 1) for i, b in enumerate(STEPS)),
                 el("z", Category.TEXT, (.1, .8, .9, .9), "After", 4)]
        got = absorb_nested(group_flowcharts(texts, page(STEPS, ARROWS)))
        self.assertEqual([e.id for e in got], ["h", "p1f1", "z"])
        self.assertEqual(got[1].text, "w0\nw1\nw2")

    def test_existing_picture_or_table_wins(self):
        for category in (Category.PICTURE, Category.TABLE):
            known = [el("k", category, (.39, .09, .61, .61))]
            self.assertEqual(group_flowcharts(known, page(STEPS, ARROWS)), known)


if __name__ == "__main__":
    unittest.main()
