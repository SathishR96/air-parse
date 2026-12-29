"""Unit tests for the tables module."""

import unittest

from docparser.processing.tables import parse_html, parse_latex, parse_pipe


class Tables(unittest.TestCase):
    LATEX = (r"\begin{tabular}{|l|c|c|}\hline \multirow{2}{*}{Item} & \multicolumn{2}{c|}"
             r"{\textbf{Cost}} \\ \cline{2-3} & 2023 & 2024 \\ \hline R\&D & 5\% & \\ "
             r"\end{tabular}")

    def test_latex_spans(self):
        table = parse_latex(self.LATEX)
        self.assertTrue(table.is_rectangular())
        self.assertEqual([len(r) for r in table.rows], [2, 2, 3])
        out = table.to_markdown()
        self.assertIn('<th rowspan="2">Item</th>', out)
        self.assertIn('<th colspan="2" align="center"><b>Cost</b></th>', out)
        self.assertIn("<td>R&amp;D</td>", out)
        self.assertEqual(parse_html(out).to_markdown().count("<tr>"), 3)

    def test_simple_becomes_pipe(self):
        table = parse_html("<table><tr><th>A</th><th>B</th></tr>"
                           "<tr><td>x|y</td><td align='right'>1<br>2</td></tr></table>")
        self.assertEqual(table.to_markdown(),
                         "| A | B |\n| --- | ---: |\n| x\\|y | 1<br>2 |")
        self.assertEqual(parse_pipe(table.to_markdown()).rows[1][0].text, "x|y")

    def test_ragged_is_detected(self):
        self.assertFalse(parse_html("<table><tr><td>1</td><td>2</td></tr>"
                                    "<tr><td>3</td></tr></table>").is_rectangular())


if __name__ == "__main__":
    unittest.main()
