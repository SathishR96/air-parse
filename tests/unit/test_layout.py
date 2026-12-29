"""Unit tests for the layout module."""

import unittest

from PIL import Image

from docparser.core.config import Settings
from docparser.core.schemas import BBox, Category, PageResult, TextRun
from docparser.ingestion.pdf import RenderedPage
from docparser.processing.layout import absorb_nested, annotate, build_blocks, recover_missing
from docparser.rendering.markdown import MarkdownRenderer

from tests.helpers import el


class Layout(unittest.TestCase):
    def test_column_major_order_merges_bands(self):
        els = [el("a", Category.TEXT, (.1, .1, .45, .2), "a", 0),
               el("b", Category.TEXT, (.1, .25, .45, .4), "b", 1),
               el("c", Category.TEXT, (.55, .1, .9, .2), "c", 2),
               el("d", Category.TEXT, (.55, .25, .9, .3), "d", 3)]
        blocks = build_blocks(els)
        self.assertEqual([[e.id for e in c.elements] for c in blocks[0]], [["a", "b"], ["c", "d"]])
        self.assertEqual(len(blocks), 1)

    def test_row_major_order_keeps_rows(self):
        els = [el("a", Category.TEXT, (.1, .1, .4, .2), "a", 0),
               el("b", Category.TEXT, (.6, .1, .9, .2), "b", 1),
               el("c", Category.TEXT, (.1, .3, .4, .4), "c", 2),
               el("d", Category.TEXT, (.6, .3, .9, .4), "d", 3)]
        self.assertEqual(len(build_blocks(els)), 2)

    def test_alignment_and_nesting(self):
        els = [el("t", Category.TITLE, (.35, .05, .65, .1), "Report", 0),
               el("r", Category.TEXT, (.7, .12, .9, .14), "Date", 1),
               el("s", Category.SECTION, (.1, .15, .3, .18), "2.1.3 Scope", 2),
               el("x", Category.LIST_ITEM, (.13, .2, .5, .22), "\u2022 one", 3),
               el("y", Category.LIST_ITEM, (.17, .23, .5, .25), "- two", 4),
               el("z", Category.TEXT, (.1, .3, .9, .4), "Body", 5)]
        annotate(els)
        self.assertEqual([e.align for e in els[:3]], ["center", "right", "left"])
        self.assertEqual(els[2].heading_level, 4)
        page = PageResult(number=1, width_px=1, height_px=1, kind="native", elements=els)
        out = MarkdownRenderer(Settings(_env_file=None)).page(page)
        self.assertIn('<div align="center">\n\n# Report\n\n</div>', out)
        self.assertIn("- one\n    - two\n\nBody", out)

    def test_nested_text_is_absorbed(self):
        kept = absorb_nested([el("p", Category.PICTURE, (.1, .1, .6, .6), "", 0),
                              el("t", Category.TEXT, (.2, .2, .3, .3), "label", 1)])
        self.assertEqual([(e.id, e.text) for e in kept], [("p", "label")])

    def test_missed_text_is_recovered_in_place(self):
        runs = [TextRun(bbox=BBox(x0=.1, y0=.3, x1=.5, y1=.32), text="Forgotten clause 7")]
        page = RenderedPage(1, Image.new("RGB", (10, 10)), "native", runs)
        got = recover_missing([el("a", Category.TEXT, (.1, .1, .9, .2), "A", 0),
                               el("b", Category.TEXT, (.1, .5, .9, .6), "B", 1)], page)
        self.assertEqual([e.text for e in got], ["A", "Forgotten clause 7", "B"])


if __name__ == "__main__":
    unittest.main()
