"""Unit tests for choosing, checking and repairing tables."""

import unittest

from PIL import Image

from docparser.clients.vllm import Completion
from docparser.core.config import Settings
from docparser.core.schemas import Category, PageResult
from docparser.processing.layout import link_tables
from docparser.processing.tables import TableBuilder, parse_html, parse_latex, parse_table
from tests.helpers import FakeGemma, el, run

CROP = Image.new("RGB", (10, 10))
LATEX = r"\begin{tabular}{ccc}Item & Q1 & Q2 \\ Pens & 10 & 20 \\ Ink & 30 & 40 \\ \end{tabular}"
ROWS = [("Item", "Q1", "Q2"), ("Pens", "10", "20"), ("Ink", "30", "40")]
RUNS = [run(.1 + .2 * c, .1 + .05 * r, .15 + .2 * c, .12 + .05 * r, text)
        for r, row in enumerate(ROWS) for c, text in enumerate(row)]


def html(rows):
    head, *body = rows
    return ("<table><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in body)
            + "</table>")


class Builder(unittest.IsolatedAsyncioTestCase):
    async def build(self, texts, latex=LATEX, runs=RUNS, **settings):
        self.gemma = FakeGemma(texts)
        table = el("t", Category.TABLE, (.1, .1, .9, .3), latex)
        builder = TableBuilder(self.gemma, Settings(_env_file=None, **settings))
        self.found = await builder.build(table, CROP, runs)
        return table

    async def test_good_table_is_accepted_first_time(self):
        got = await self.build([html(ROWS)])
        self.assertEqual((got.content_source, got.warnings, len(self.gemma.prompts)),
                         ("gemma", [], 1))
        self.assertIn("Pens | 10 | 20", self.gemma.prompts[0][1])
        self.assertEqual((got.data["rows"], got.data["columns"]), (3, 3))

    async def test_one_wrong_digit_in_a_large_table_is_caught(self):
        rows = [("Id", "Value")] + [(f"row{i}", str(1000 + i)) for i in range(60)]
        latex = (r"\begin{tabular}{cc}" + r" \\ ".join(" & ".join(r) for r in rows)
                 + r"\end{tabular}")
        wrong = [*rows[:30], (rows[30][0], "7777"), *rows[31:]]
        got = await self.build([html(wrong), html(rows)], latex, runs=[])
        self.assertIn("7777", self.gemma.prompts[1][1])  # told exactly what was wrong
        self.assertIn("1029", self.gemma.prompts[1][1])
        self.assertEqual((got.content_source, got.warnings), ("gemma", []))

    async def test_values_in_swapped_columns_are_caught(self):
        swapped = [ROWS[0], ("Pens", "20", "10"), ROWS[2]]
        got = await self.build([html(swapped)])
        self.assertIn("wrong row or column", self.gemma.prompts[1][1])
        self.assertEqual((got.content_source, got.warnings), ("nemotron", []))
        self.assertIn("| Pens | 10 | 20 |", got.content)

    async def test_wrong_nemotron_table_does_not_win_over_better_gemma(self):
        bad = r"\begin{tabular}{cc}Item & Q1 \\ Pens & 99 \\ \end{tabular}"
        got = await self.build([html(ROWS)], bad)
        self.assertEqual((got.content_source, got.warnings), ("gemma", []))

    async def test_structure_dispute_on_a_scan_is_reported(self):
        moved = [("Item", "Q1", "Q2"), ("Ink", "20", "40"), ("Pens", "30", "10")]
        got = await self.build([html(moved)], runs=[])
        self.assertEqual(len(self.gemma.prompts), 2)
        self.assertTrue(any("disagree" in w for w in got.warnings))

    async def test_long_table_uses_verified_nemotron_without_asking(self):
        got = await self.build([html(ROWS)], gemma_max_tokens=20)
        self.assertEqual((self.gemma.prompts, got.content_source, got.warnings),
                         ([], "nemotron", []))

    async def test_truncated_answer_is_not_repeated(self):
        got = await self.build([Completion("<table><tr><td>Item", True)])
        self.assertEqual((len(self.gemma.prompts), got.content_source), (1, "nemotron"))

    async def test_text_missing_from_the_table_is_listed(self):
        note = run(.1, .27, .6, .29, "Prices exclude VAT")
        got = await self.build([html(ROWS)], runs=[*RUNS, note])
        self.assertIn("- Prices exclude VAT", got.content)
        self.assertTrue(got.warnings)

    async def test_no_source_text(self):
        got = await self.build([html(ROWS)], latex="", runs=[])
        self.assertEqual((got.content_source, len(self.gemma.prompts)), ("gemma", 1))
        self.assertIn("no source text", got.warnings[0])

    async def test_nothing_usable_keeps_raw_text(self):
        got = await self.build(["sorry"], latex="A 1\nB 2", runs=[])
        self.assertFalse(self.found)
        self.assertIn("A 1\nB 2", got.content)


class Parsing(unittest.TestCase):
    def test_short_rows_and_long_spans_are_repaired(self):
        table = parse_html("<table><tr><th>a</th><th>b</th></tr><tr><td rowspan=9>1</td>"
                           "</tr></table>").repair()
        self.assertTrue(table.is_rectangular())
        self.assertEqual(table.to_markdown().splitlines()[-1], "| 1 |  |")

    def test_cell_formatting_survives(self):
        table = parse_html("<table><tr><td><p>one</p><p>two</p></td><td>5 m<sup>2</sup></td>"
                           "<td><b>Sum</b> &lt;5</td></tr></table>")
        self.assertEqual([c.text for c in table.rows[0]],
                         ["one\ntwo", "5 m\u00b2", "**Sum** <5"])

    def test_latex_line_break_inside_cell(self):
        table = parse_latex(r"\begin{tabular}{cc}\makecell{a \\ b} & c \\ \end{tabular}")
        self.assertEqual([c.text for c in table.rows[0]], ["a\nb", "c"])

    def test_not_a_table(self):
        self.assertIsNone(parse_table("just words"))


class Continuation(unittest.TestCase):
    def pages(self, columns):
        first = el("a", Category.TABLE, (.1, .5, .9, .95))
        second = el("b", Category.TABLE, (.1, .1, .9, .3))
        first.data, second.data = {"columns": 3}, {"columns": columns}
        footer = el("f", Category.PAGE_FOOTER, (.1, .96, .9, .98), "1")
        pages = [PageResult(number=1, width_px=1, height_px=1, kind="native",
                            elements=[first, footer]),
                 PageResult(number=2, width_px=1, height_px=1, kind="native", elements=[second])]
        link_tables(pages)
        return second.continues

    def test_linked_only_with_equal_columns(self):
        self.assertEqual(self.pages(3), "a")
        self.assertIsNone(self.pages(4))


if __name__ == "__main__":
    unittest.main()
