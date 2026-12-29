"""Unit tests for the review module."""

import unittest

from docparser.core.schemas import Category, PageResult
from docparser.processing.review import LayoutReviewer, ReviewItem

from tests.helpers import el


class Review(unittest.TestCase):
    def test_implausible_alignment_is_rejected(self):
        e = el("a", Category.TEXT, (.05, .1, .3, .2), "x")
        LayoutReviewer._apply(e, ReviewItem(id="a", align="right", indent=5, heading_level=0,
                                            join_previous=False))
        self.assertEqual((e.align, e.indent), ("left", 0))

    def test_join_only_unfinished(self):
        page = PageResult(number=1, width_px=1, height_px=1, kind="native", elements=[
            el("a", Category.TEXT, (0, 0, 1, .1), "The con-"),
            el("b", Category.TEXT, (0, .1, 1, .2), "tract ends."),
            el("c", Category.TEXT, (0, .2, 1, .3), "New one.")])
        LayoutReviewer._join(page, {"b", "c"})
        self.assertEqual([e.text for e in page.elements], ["The contract ends.", "New one."])


if __name__ == "__main__":
    unittest.main()
