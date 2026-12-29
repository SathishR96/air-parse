"""End-to-end tests against mock endpoints and generated documents."""

import base64
import io
import json
import re
import tempfile
import unittest
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, ImageDraw

from docparser.core.config import Settings
from docparser.core.exceptions import ConversionError, DocumentError, ModelError
from docparser.ingestion.converter import find_soffice
from docparser.ingestion.pdf import PdfSource
from docparser.pipeline import DocumentParser

from tests.mock_vllm import MockVllm
from tests.office_shapes import LABELS, make_docx, make_pptx

PAGE = (
    "<x_0.285><y_0.05>Quarterly Report<x_0.666><y_0.09><class_Title>"
    "<x_0.1><y_0.15>Left column text.<x_0.45><y_0.3><class_Text>"
    "<x_0.55><y_0.15>Right column text.<x_0.9><y_0.3><class_Text>"
    r"<x_0.1><y_0.35>\begin{tabular}{cc}Item & Cost \\ Pens & 12.50 \\\end{tabular}"
    "<x_0.9><y_0.45><class_Table>"
    "<x_0.1><y_0.5>Start\nApproved?\nHidden note 42<x_0.9><y_0.75><class_Picture>"
    "<x_0.1><y_0.8>30 60<x_0.9><y_0.95><class_Chart>")
GOOD_TABLE = ("<table><tr><th>Item</th><th>Cost</th></tr>"
              "<tr><td>Pens</td><td align='right'>12.50</td></tr></table>")


def sent_image(body, part):
    """Decode the image in the given content part of a request."""
    url = body["messages"][0]["content"][part]["image_url"]["url"]
    return Image.open(io.BytesIO(base64.b64decode(url.split(",")[1])))


def gemma_reply(body, table=GOOD_TABLE):
    """Answer each prompt type the way Gemma is expected to."""
    prompt = body["messages"][0]["content"][1]["text"]
    if "response_format" not in body:
        return table
    name = body["response_format"]["json_schema"]["name"]
    if name == "VisualKind":
        # In PAGE the chart region is much flatter than the flow chart region.
        image = sent_image(body, 0)
        return json.dumps({"kind": "chart" if image.width > 3.5 * image.height else "flowchart"})
    if name == "Flowchart":
        return json.dumps({"nodes": [{"id": "n1", "label": "Start", "shape": "terminal"},
                                     {"id": "n2", "label": "Approved?", "shape": "decision"}],
                           "edges": [{"source": "n1", "target": "n2"}], "title": "Approval",
                           "description": "Start, then approval."})
    if name == "Chart":
        return json.dumps({"chart_type": "bar", "interpretation": "Q2 doubles Q1.", "series": [
            {"name": "Sales", "points": [{"label": "Q1", "value": "30"},
                                         {"label": "Q2", "value": "60"}]}]})
    ids = re.findall(r'"id": "(\w+)"', prompt)
    return json.dumps({"items": [{"id": i, "align": "left", "indent": 0, "heading_level": 0,
                                  "join_previous": False} for i in ids if i != "p1e1"]})


class PipelineTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dir = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def scan(self, pages=1):
        """Write an image-only PDF."""
        image = Image.new("RGB", (850, 1100), "white")
        ImageDraw.Draw(image).rectangle((100, 550, 760, 820), outline="black", width=4)
        path = self.dir / "scan.pdf"
        image.save(path, save_all=True, append_images=[image] * (pages - 1))
        return path

    async def run_parser(self, path, nemotron=lambda b: PAGE, gemma=gemma_reply, **extra):
        servers = MockVllm("nemo", nemotron), MockVllm("gemma", gemma)
        for server in servers:
            self.addCleanup(server.close)
        self.nemo, self.gemma = servers
        settings = Settings(_env_file=None, nemotron_base_url=servers[0].url,
                            nemotron_model="nemo", gemma_base_url=servers[1].url,
                            gemma_model="gemma", max_retries=0, **extra)
        async with DocumentParser(settings) as parser:
            await parser.check_endpoints()
            return await parser.parse(path, self.dir / "out")

    async def test_scanned_page(self):
        result = await self.run_parser(self.scan())
        out = Path(result.output_dir)
        text = (out / "document.md").read_text(encoding="utf-8")
        self.assertEqual(result.pages[0].kind, "scanned")
        self.assertIn('<div align="center">\n\n# Quarterly Report', text)
        self.assertIn("| Pens | 12.50 |", text)
        self.assertIn('n1 --> n2', text)
        self.assertIn("- Hidden note 42", text)  # text the interpretation left out
        self.assertIn("**Interpretation:** Q2 doubles Q1.", text)
        self.assertRegex(text, r'(?s)<td width="50%".*Left column.*<td width="50%".*Right column')
        self.assertLess(text.index("Right column"), text.index("| Pens"))
        for link in re.findall(r"\]\(<(.+?)>\)", text):
            self.assertTrue((out / link).is_file(), link)
        page = (out / "pages/page_0001.md").read_text(encoding="utf-8")
        for link in re.findall(r"\]\(<(.+?)>\)", page):
            self.assertTrue((out / "pages" / link).is_file(), link)

    async def test_nemotron_request_and_box_mapping(self):
        result = await self.run_parser(self.scan())
        body = self.nemo.requests[0]
        self.assertEqual([p["type"] for p in body["messages"][0]["content"]],
                         ["text", "image_url"])
        self.assertIs(body["skip_special_tokens"], False)
        self.assertEqual(sent_image(body, 1).size, (1664, 2048))
        # 850x1100 fills the canvas height but only part of its width.
        box = result.pages[0].elements[0].bbox
        self.assertAlmostEqual(box.x0, 0.285 * 1664 / (2048 * 850 / 1100), places=2)
        self.assertAlmostEqual(box.y0, 0.05, places=3)

    async def test_invented_table_value_is_rejected(self):
        bad = GOOD_TABLE.replace("12.50", "99.99")
        result = await self.run_parser(self.scan(), gemma=lambda b: gemma_reply(b, bad))
        table = next(e for e in result.pages[0].elements if e.category.value == "Table")
        self.assertEqual(table.content_source, "nemotron")
        self.assertIn("12.50", table.content)
        self.assertNotIn("99.99", table.content)

    async def test_gemma_down_degrades_but_keeps_content(self):
        def fail(_):
            raise RuntimeError("boom")
        result = await self.run_parser(self.scan(), gemma=fail)
        text = result.pages[0].markdown
        self.assertIn("12.50", text)
        self.assertIn("- Hidden note 42", text)
        self.assertTrue(result.warnings)

    async def test_one_failed_page_does_not_lose_the_document(self):
        calls = []

        def flaky(_):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("bad page")
            return PAGE
        result = await self.run_parser(self.scan(3), nemotron=flaky, page_concurrency=1)
        self.assertEqual(len(result.pages), 3)
        self.assertEqual(result.pages[1].elements[0].source, "fallback")

    async def test_all_pages_failing_raises(self):
        def fail(_):
            raise RuntimeError("down")
        with self.assertRaises(ModelError):
            await self.run_parser(self.scan(), nemotron=fail)

    async def test_bad_inputs(self):
        broken = self.dir / "broken.pdf"
        broken.write_bytes(b"not a pdf")
        with self.assertRaises(DocumentError):
            await self.run_parser(broken)
        with self.assertRaises(DocumentError):
            await self.run_parser(self.dir / "x.txt")

    async def test_office_documents(self):
        try:
            find_soffice(None)
            import docx
            import pptx
            from pptx.util import Inches
        except (ConversionError, ImportError) as exc:
            self.skipTest(str(exc))
        word = docx.Document()
        word.add_heading("Quarterly Report", 0)
        word.add_paragraph("The confidential appendix number is ZX81.")
        word.save(self.dir / "d.docx")
        deck = pptx.Presentation()
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        slide.shapes.add_textbox(Inches(1), Inches(1), Inches(6), Inches(1)
                                 ).text_frame.text = "Slide text about ZX81 hardware"
        deck.save(self.dir / "s.pptx")
        for name in ("d.docx", "s.pptx"):
            title = "<x_0.3><y_0.9>End<x_0.4><y_0.95><class_Text>"
            result = await self.run_parser(self.dir / name, nemotron=lambda b, t=title: t)
            self.assertEqual(result.pages[0].kind, "native")
            self.assertIn("ZX81", result.pages[0].markdown)  # recovered from the text layer

    async def check_drawn_flowchart(self, name, make):
        """Nemotron reports only loose text; the drawn shapes must become a flow chart."""
        try:
            find_soffice(None)
            make(self.dir / name)
        except (ConversionError, ImportError) as exc:
            self.skipTest(str(exc))
        result = await self.run_parser(
            self.dir / name, nemotron=lambda b: "<x_0.1><y_0.95>End<x_0.2><y_0.97><class_Text>")
        page = result.pages[0]
        flows = [e for e in page.elements if e.source == "shape_layer"]
        self.assertEqual([e.kind for e in flows], ["flowchart"])
        self.assertIn("```mermaid", page.markdown)
        # The labels reach Gemma as evidence and are not repeated as loose paragraphs.
        self.assertEqual([e.text for e in page.elements
                          if e.source == "text_layer" and any(x in e.text for x in LABELS)], [])
        prompts = [r["messages"][0]["content"][1]["text"] for r in self.gemma.requests]
        flow_prompt = next(p for p in prompts if "is a flow chart" in p)
        for label in LABELS:
            self.assertIn(label, flow_prompt)

    async def test_flowchart_drawn_in_powerpoint(self):
        await self.check_drawn_flowchart("flow.pptx", make_pptx)

    async def test_flowchart_drawn_in_word(self):
        await self.check_drawn_flowchart("flow.docx", make_docx)

    async def test_flowchart_labelled_as_chart(self):
        raw = "<x_0.1><y_0.5>Start<x_0.9><y_0.75><class_Chart>"

        def gemma(body):
            if "VisualKind" in json.dumps(body.get("response_format", "")):
                return '{"kind": "flowchart"}'
            return gemma_reply(body)
        result = await self.run_parser(self.scan(), nemotron=lambda b: raw, gemma=gemma)
        self.assertEqual(result.pages[0].elements[0].kind, "flowchart")
        self.assertIn("```mermaid", result.pages[0].markdown)

    def test_rotated_page_boxes_match_the_rendering(self):
        try:
            from reportlab.pdfgen import canvas
        except ImportError as exc:
            self.skipTest(str(exc))
        path = self.dir / "r.pdf"
        pdf = canvas.Canvas(str(path), pagesize=(400, 600))
        pdf.drawString(40, 550, "Some text placed at the top left corner")
        pdf.save()
        doc = pdfium.PdfDocument(path)
        doc[0].set_rotation(90)
        doc.save(self.dir / "r90.pdf")
        doc.close()
        with PdfSource(self.dir / "r90.pdf", Settings(_env_file=None)) as source:
            page = source.load(1)
        self.assertGreater(page.image.width, page.image.height)
        box = page.runs[0].bbox
        region = page.image.crop((int(box.x0 * page.image.width), int(box.y0 * page.image.height),
                                  int(box.x1 * page.image.width), int(box.y1 * page.image.height)))
        self.assertLess(region.convert("L").getextrema()[0], 100)
        self.assertGreater(box.x0, 0.8)


if __name__ == "__main__":
    unittest.main()
