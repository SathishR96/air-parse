"""Unit tests for image interpretation, its checks and its fallbacks."""

import unittest

from PIL import Image

from docparser.core.config import Settings
from docparser.core.exceptions import ModelError
from docparser.core.schemas import Category
from docparser.processing.tables import TableBuilder
from docparser.processing.visuals import VisualInterpreter, describe_context
from tests.helpers import FakeGemma, el, run

CROP = Image.new("RGB", (10, 10))
DOWN = ModelError("bad json")


def chart(value="30", text="Q1 is 30."):
    return {"title": "Sales", "chart_type": "bar", "interpretation": text,
            "series": [{"name": "2024", "points": [{"label": "Q1", "value": value}]}]}


def flow(*labels):
    nodes = [{"id": f"n{i}", "label": label} for i, label in enumerate(labels)]
    edges = [{"source": f"n{i}", "target": f"n{i + 1}"} for i in range(len(labels) - 1)]
    return {"nodes": nodes, "edges": edges, "description": "Steps."}


class Interpreter(unittest.IsolatedAsyncioTestCase):
    async def interpret(self, kind, objects=None, texts=(), text="", runs=(), context="",
                        category=Category.PICTURE, caption=None):
        kinds = [DOWN] if kind is None else [{"kind": kind}]
        self.gemma = FakeGemma(texts, {"VisualKind": kinds, **(objects or {})})
        picture = el("p", category, (.1, .1, .9, .5), text)
        picture.asset, picture.caption = "assets/p.png", caption
        tables = TableBuilder(self.gemma, Settings(_env_file=None))
        await VisualInterpreter(self.gemma, tables).interpret(picture, CROP, list(runs), context)
        return picture

    def calls(self, name):
        return [prompt for n, prompt in self.gemma.prompts if n == name]

    async def test_photo_uses_context_and_caption(self):
        got = await self.interpret(
            "photo", {"Description": [{"title": "Pump", "description": "A red pump. It leaks."}]},
            context="Caption: Figure 2: Pump station", caption="Figure 2: Pump station")
        prompt = self.calls("Description")[0]
        self.assertIn("Figure 2: Pump station", prompt)
        self.assertIn("main subject", prompt)
        self.assertTrue(got.content.startswith("![Figure 2: Pump station](<assets/p.png>)"))
        self.assertIn("**Description:** A red pump. It leaks.", got.content)

    async def test_alt_text_without_caption_is_the_first_sentence(self):
        got = await self.interpret(
            "photo", {"Description": [{"description": "A [red] pump. It leaks."}]})
        self.assertTrue(got.content.startswith("![A red pump.]("))

    async def test_failed_chart_becomes_description(self):
        got = await self.interpret("chart", {
            "Chart": [DOWN], "Description": [{"title": "T", "description": "Bars rise."}]})
        self.assertIn("Bars rise.", got.content)
        self.assertIn("described instead", got.warnings[0])

    async def test_failed_json_becomes_plain_description(self):
        got = await self.interpret("photo", {"Description": [DOWN]},
                                   texts=["# A bridge\nover a river."])
        self.assertIn("**Description:** A bridge\nover a river.", got.content)
        self.assertEqual(len(self.calls("Description")), 1)

    async def test_everything_failing_keeps_image_and_text(self):
        got = await self.interpret(None, text="Valve 7\nOpen")
        self.assertIn("(<assets/p.png>)", got.content)
        self.assertIn("- Valve 7\n- Open", got.content)
        self.assertIn("could not be interpreted", got.warnings[-1])

    async def test_nemotron_chart_data_is_used_when_gemma_fails(self):
        latex = r"\begin{tabular}{cc}Year & Sales \\ 2023 & 55 \\ \end{tabular}"
        got = await self.interpret(None, text=latex, category=Category.CHART)
        self.assertIn("| 2023 | 55 |", got.content)
        self.assertNotIn("tabular", got.content)

    async def test_missing_flowchart_box_is_asked_for_again(self):
        got = await self.interpret(
            "flowchart", {"Flowchart": [flow("Start", "End"), flow("Start", "Check stock", "End")]},
            text="Start\nCheck stock\nEnd")
        self.assertIn("Check stock", self.calls("Flowchart")[1].rsplit("left out", 1)[1])
        self.assertIn('["Check stock"]', got.content)
        self.assertNotIn("Other text", got.content)

    async def test_unprinted_chart_value_is_marked_approximate(self):
        runs = [run(.1, .1, .2, .2, "Sales 2024"), run(.1, .3, .2, .4, "Q1"),
                run(.1, .4, .2, .5, "0 50")]
        got = await self.interpret("chart", {"Chart": [chart("31", "Q1 is 31, up 12%.")]},
                                   runs=runs)
        self.assertIn("| Q1 | ~31 |", got.content)
        self.assertTrue(any("marked as approximate" in w for w in got.warnings))
        self.assertTrue(any("12" in w and "interpretation" in w for w in got.warnings))
        self.assertIn("- 0 50", got.content)

    async def test_printed_chart_value_stays_exact(self):
        runs = [run(.1, .1, .2, .2, "Sales 2024"), run(.1, .3, .2, .4, "Q1 30")]
        got = await self.interpret("chart", {"Chart": [chart()]}, runs=runs)
        self.assertIn("| Q1 | 30 |", got.content)
        self.assertEqual(got.warnings, [])
        self.assertEqual(got.data["series"][0]["points"][0]["value"], "30")


class Context(unittest.TestCase):
    def test_caption_section_and_reference(self):
        picture = el("p", Category.PICTURE, (.1, .3, .9, .5), order=2)
        elements = [el("h", Category.SECTION, (.1, .1, .5, .12), "## Pumps", 0),
                    el("x", Category.TEXT, (.1, .15, .9, .2), "Fig. 12 is elsewhere.", 1), picture,
                    el("c", Category.CAPTION, (.1, .51, .9, .53), "Figure 1: Pump", 3),
                    el("y", Category.TEXT, (.1, .6, .9, .7), "As Fig. 1 shows, it leaks.", 4)]
        self.assertEqual(describe_context(picture, elements),
                         "Caption: Figure 1: Pump\nSection: Pumps\n"
                         "Mentioned in: As Fig. 1 shows, it leaks.")
        self.assertEqual(picture.caption, "Figure 1: Pump")


if __name__ == "__main__":
    unittest.main()
