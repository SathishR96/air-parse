"""Unit tests for the nemotron module."""

import unittest

from docparser.clients.nemotron import parse_output
from docparser.core.schemas import Category


class NemotronOutput(unittest.TestCase):
    def test_documented_sample(self):
        raw = ("</s><s><x_0.0771><y_0.4789>5.6. Compute Capability<x_0.5098><y_0.5086>"
               "<class_Section-header>\n\n<x_0.1><y_0.6>a < b\nc<x_0.2><y_0.7><class_Text>")
        got = parse_output(raw)
        self.assertEqual([(g.label, g.text) for g in got],
                         [("Section-header", "5.6. Compute Capability"), ("Text", "a < b\nc")])
        self.assertEqual(got[0].box, (0.0771, 0.4789, 0.5098, 0.5086))

    def test_truncated_tail_is_kept(self):
        got = parse_output("<x_0.1><y_0.1>A<x_0.2><y_0.2><class_Text><x_0.1><y_0.3>cut off he")
        self.assertEqual(got[1].text, "cut off he")

    def test_nim_json(self):
        got = parse_output('[[{"bbox":{"xmin":0.1,"ymin":0.2,"xmax":0.3,"ymax":0.4},'
                           '"text":"hi","type":"Title"}]]')
        self.assertEqual((got[0].label, got[0].box), ("Title", (0.1, 0.2, 0.3, 0.4)))

    def test_unknown_label(self):
        self.assertIs(Category.from_label("section_header"), Category.SECTION)
        self.assertIs(Category.from_label("Mystery"), Category.TEXT)


if __name__ == "__main__":
    unittest.main()
