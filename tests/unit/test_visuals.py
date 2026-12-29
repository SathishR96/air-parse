"""Unit tests for the visuals module."""

import unittest

from docparser.processing.visuals import Chart, Flowchart, render_chart, render_flowchart


class Visuals(unittest.TestCase):
    def test_flowchart(self):
        flow = Flowchart.model_validate({
            "nodes": [{"id": "end", "label": 'Say "hi"', "shape": "terminal"},
                      {"id": "b", "label": "OK?", "shape": "decision"}],
            "edges": [{"source": "end", "target": "b", "label": "yes"},
                      {"source": "b", "target": "zz"}], "description": "d"})
        out, warnings = render_flowchart(flow)
        self.assertIn('n1(["Say #quot;hi#quot;"])', out)
        self.assertIn('n2{"OK?"}', out)
        self.assertIn('n1 -->|"yes"| n2', out)
        self.assertEqual(len(warnings), 1)

    def test_chart_keeps_repeated_x(self):
        chart = Chart.model_validate({"chart_type": "scatter", "interpretation": "i", "series": [
            {"name": "s", "points": [{"label": "1", "value": "2"},
                                     {"label": "1", "value": "3", "estimated": True}]}]})
        out = render_chart(chart)
        self.assertIn("| s | 1 | 2 |", out)
        self.assertIn("| s | 1 | ~3 |", out)


if __name__ == "__main__":
    unittest.main()
