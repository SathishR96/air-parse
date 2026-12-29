"""Interpretation of pictures, charts and flow charts with Gemma."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, TypeVar

from PIL import Image
from pydantic import BaseModel, Field

from docparser.clients.gemma import GemmaClient
from docparser.core.exceptions import ModelError
from docparser.core.schemas import HEADINGS, Category, Element, TextRun
from docparser.processing.tables import Cell, Table, TableBuilder, parse_table, rows_text
from docparser.processing.textutil import coverage, missing_lines, numbers

logger = logging.getLogger(__name__)

# Kinds that Gemma may assign to a region Nemotron labelled as a chart. Nemotron also
# uses that label for flow charts; any other answer is more likely Gemma's mistake.
_CHART_LIKE = ("chart", "table", "flowchart", "diagram")
_MIN_COVERAGE = 0.8  # share of the known text an extraction should contain
_LABEL = re.compile(r"^\W*(fig(?:ure)?|chart|diagram|image|exhibit|table)\.?\s*(\d+(?:[.-]\d+)*)",
                    re.IGNORECASE)

SchemaT = TypeVar("SchemaT", bound=BaseModel)
Shape = Literal["process", "decision", "terminal", "data"]


class VisualKind(BaseModel):
    """Answer to the classification prompt."""

    kind: Literal["flowchart", "chart", "table", "diagram", "photo", "screenshot",
                  "logo", "signature", "text", "decorative"]


class Node(BaseModel):
    """A box in a flow chart."""

    id: str
    label: str
    shape: Shape = "process"


class Edge(BaseModel):
    """An arrow in a flow chart."""

    source: str
    target: str
    label: str = ""


class Flowchart(BaseModel):
    """Structure of a flow chart or box-and-arrow diagram."""

    title: str = ""
    direction: Literal["TD", "LR"] = "TD"
    nodes: list[Node]
    edges: list[Edge]
    description: str


class Point(BaseModel):
    """One data point; values stay strings to keep units and formatting."""

    label: str
    value: str
    estimated: bool = False


class Series(BaseModel):
    """A named data series."""

    name: str
    points: list[Point]


class Chart(BaseModel):
    """Data and meaning of a chart."""

    title: str = ""
    chart_type: str
    x_axis: str = ""
    y_axis: str = ""
    series: list[Series]
    interpretation: str


class Description(BaseModel):
    """Description of any other picture."""

    title: str = ""
    description: str
    visible_text: list[str] = Field(default_factory=list)


_CLASSIFY = """Classify this image, cropped from a document page.
flowchart: boxes joined by arrows showing a process or decisions.
chart: a plot of data (bar, line, pie, scatter, area, gauge).
table: rows and columns of text. diagram: any other technical or schematic drawing.
photo, screenshot, logo, signature: as named. text: only words or an equation.
decorative: a plain shape, line or background with no information.
Answer as JSON: {"kind": "..."}"""

_FLOW = """This image is a flow chart or diagram. Extract its structure as JSON.
- nodes: every box, with a short unique id (n1, n2, ...), its exact text, and its shape:
  decision for diamonds, terminal for start/end, data for input/output, otherwise process.
- edges: every arrow, from source id to target id, with the exact text on the arrow, if any.
  Follow the arrow heads. Do not invent arrows.
- direction: TD if it flows downwards, LR if it flows to the right.
- description: explain the whole process step by step, including every branch.
"""

_CHART = """This image is a chart. Extract its content as JSON.
- title, chart_type, x_axis and y_axis: exact text, with units.
- series: every series in the legend with every data point. label is the category or x value.
  Copy printed values exactly. If a value is not printed, read it from the axis and set
  estimated to true.
- interpretation: state what the chart shows: trends, highest and lowest values, comparisons.
  Use only what is visible.
"""

_DESCRIBE = """Describe this image from a document as JSON, for a reader who cannot see it.
{focus}
- title: a short, specific name for the image.
- description: start with one sentence that says what the image is and shows. Then give every
  meaningful detail, from the most to the least important.
- visible_text: every piece of text in the image, copied exactly, in reading order.
Report only what is visible. Do not guess names, places, causes or values. If something cannot
be read, say so.
"""

_FOCUS = {
    "photo": "Cover the main subject, its condition, the setting, actions and relative positions. "
             "Do not name a person unless a caption or visible text does.",
    "screenshot": "Cover the application or page shown, its sections, the state of controls, "
                  "selected items, entered values and any message.",
    "diagram": "Cover every component, how the components are connected or arranged, "
               "all dimensions and labels, and what the diagram explains.",
    "flowchart": "Cover every step, its order, each decision and its branches.",
    "chart": "Cover the chart type, axes, units, legend, each series, trends and extremes.",
    "table": "Cover the column headings and the content of every row.",
    "logo": "Name the organisation only if its name is written in the logo. Be brief.",
    "signature": "Say that it is a signature or stamp and copy printed text only. Be brief.",
    "text": "The image is mainly text or an equation. Copy it completely into visible_text and "
            "keep the description to one sentence.",
    "decorative": "Be brief.",
}

_CONTEXT = """
Context from the document around the image. Use it to understand the image and to choose the
right terms, but do not report it as something visible:
<context>
{}
</context>"""

_FALLBACK = """Describe this image from a document in plain sentences. Say what it is, what it
shows and every detail that is clearly visible. Do not guess."""

_EVIDENCE = "\nText already read from this region (use it for exact spelling):\n<text>\n{}\n</text>"

_INCOMPLETE = """
Your previous answer left out this text, which is in the image. Include it where it belongs:
{}"""


@dataclass
class Evidence:
    """What is known about a picture before Gemma looks at it."""

    text: str                 # all text known to be in the region
    exact: str                # the part that comes from the PDF text layer
    context: str              # caption, section and referring paragraph
    data: Table | None        # Nemotron's own reading of a chart as a table

    def hint(self) -> str:
        """Return the prompt section that carries this evidence."""
        return ((_CONTEXT.format(self.context) if self.context else "")
                + (_EVIDENCE.format(self.text) if self.text else ""))


def gather_evidence(el: Element, runs: list[TextRun], context: str) -> Evidence:
    """Combine the text layer with whatever Nemotron read in the picture."""
    data = parse_table(el.text)
    seen = data.plain_text() if data else el.text
    exact = rows_text(runs).replace(" | ", "\n")
    # Pictures can mix real text with text in pixels, which only Nemotron can read. Lines
    # that mostly match the text layer are the same words with OCR errors.
    extra = missing_lines(seen, exact, min_share=0.5) if exact else seen.splitlines()
    text = "\n".join([*exact.splitlines(), *extra]).strip()
    return Evidence(text, exact, context, data)


def describe_context(el: Element, elements: list[Element]) -> str:
    """Set ``el.caption`` and return caption, section and referring paragraph."""
    def distance(other: Element) -> float:
        if min(el.bbox.x1, other.bbox.x1) <= max(el.bbox.x0, other.bbox.x0):
            return 1.0
        return max(other.bbox.y0 - el.bbox.y1, el.bbox.y0 - other.bbox.y1, 0.0)

    parts = []
    captions = [e for e in elements if e.category is Category.CAPTION and distance(e) < 0.06]
    if captions:
        el.caption = " ".join(min(captions, key=distance).text.split())
        parts.append(f"Caption: {el.caption}")
    headings = [e for e in elements if e.category in HEADINGS and e.order < el.order]
    if headings:
        parts.append(f"Section: {max(headings, key=lambda e: e.order).text.lstrip('# ')}")
    if el.caption and (label := _LABEL.match(el.caption)):
        word = label.group(1).lower()
        word = r"fig(?:ure)?s?" if word.startswith("fig") else word
        pattern = re.compile(rf"\b{word}\.?\s*{re.escape(label.group(2))}(?![.-]?\d)",
                             re.IGNORECASE)
        for other in elements:
            if other.category in (Category.TEXT, Category.LIST_ITEM) and pattern.search(other.text):
                parts.append(f"Mentioned in: {' '.join(other.text.split())[:400]}")
                break
    return "\n".join(parts)


def _clean(text: str) -> str:
    """Remove Markdown that would break the page structure from generated prose."""
    lines = (re.sub(r"^\s*(?:#{1,6}\s+|```\w*|>\s+)", "", ln).strip() for ln in text.splitlines())
    return "\n".join(line for line in lines if line)


def _alt_text(el: Element, title: str, description: str) -> str:
    """Build a one-line alternative text from the best information available."""
    sentence = re.split(r"(?<=[.!?])\s", " ".join(description.split()), maxsplit=1)[0]
    text = el.caption or title or sentence or el.kind or "image"
    text = " ".join(re.sub(r"[\[\]*`<>]", " ", text).split())
    return text if len(text) <= 150 else text[:147].rsplit(" ", 1)[0] + "..."


def _mermaid_label(text: str) -> str:
    """Escape text for use inside a quoted Mermaid label."""
    text = text.replace("&", "#amp;").replace('"', "#quot;")
    text = text.replace("<", "#lt;").replace(">", "#gt;")
    return "<br/>".join(line.strip() for line in text.splitlines() if line.strip()) or " "


def render_flowchart(flow: Flowchart) -> tuple[str, list[str]]:
    """Render valid Mermaid from a flow chart, reporting edges that were dropped."""
    shapes = {"process": '["{}"]', "decision": '{{"{}"}}', "terminal": '(["{}"])',
              "data": '[/"{}"/]'}
    ids: dict[str, str] = {}
    lines, warnings = [f"flowchart {flow.direction}"], []
    for node in flow.nodes:
        if node.id in ids:
            warnings.append(f"duplicate flow chart node id '{node.id}'")
            continue
        ids[node.id] = f"n{len(ids) + 1}"  # model ids may be Mermaid keywords such as "end"
        lines.append(f"    {ids[node.id]}{shapes[node.shape].format(_mermaid_label(node.label))}")
    for edge in flow.edges:
        if edge.source not in ids or edge.target not in ids:
            warnings.append(f"dropped arrow {edge.source}->{edge.target}: unknown node")
            continue
        label = f'|"{_mermaid_label(edge.label)}"|' if edge.label.strip() else ""
        lines.append(f"    {ids[edge.source]} -->{label} {ids[edge.target]}")
    linked = {i for e in flow.edges for i in (e.source, e.target) if e.source in ids
              and e.target in ids}
    if alone := [n.label for n in flow.nodes if n.id not in linked]:
        warnings.append(f"flow chart boxes without any arrow: {', '.join(alone[:10])}")
    return "```mermaid\n" + "\n".join(lines) + "\n```", warnings


def render_chart(chart: Chart) -> str:
    """Render chart data as a table with one column per series."""
    labels = list(dict.fromkeys(p.label for s in chart.series for p in s.points))
    values = [{p.label: ("~" if p.estimated else "") + p.value for p in s.points}
              for s in chart.series]
    parts = [f"**Chart type:** {chart.chart_type}"]
    if chart.x_axis or chart.y_axis:
        parts.append(f"**Axes:** x = {chart.x_axis or 'not labelled'}; "
                     f"y = {chart.y_axis or 'not labelled'}")
    if any(len(v) != len(s.points) for v, s in zip(values, chart.series)):
        # Repeated x values (scatter plots) cannot be pivoted without losing points.
        rows = [[Cell(h, header=True) for h in ("Series", chart.x_axis or "X", "Value")]]
        rows += [[Cell(s.name), Cell(p.label), Cell(("~" if p.estimated else "") + p.value)]
                 for s in chart.series for p in s.points]
        parts.append(Table(rows).to_markdown())
    elif labels:
        rows = [[Cell(chart.x_axis or "Category", header=True),
                 *(Cell(s.name or "Value", header=True) for s in chart.series)]]
        rows += [[Cell(label), *(Cell(v.get(label, "")) for v in values)] for label in labels]
        parts.append(Table(rows).to_markdown())
    if any(p.estimated for s in chart.series for p in s.points):
        parts.append("*Values marked ~ are read from the axis and are approximate.*")
    parts.append(f"**Interpretation:** {_clean(chart.interpretation)}")
    return "\n\n".join(parts)


def flowchart_text(flow: Flowchart) -> str:
    """Return the text of all boxes and arrows."""
    return "\n".join([flow.title, *(n.label for n in flow.nodes), *(e.label for e in flow.edges)])


def chart_text(chart: Chart) -> str:
    """Return every label and value of a chart."""
    return "\n".join([chart.title, chart.x_axis, chart.y_axis,
                      *(f"{s.name}\n" + "\n".join(f"{p.label} {p.value}" for p in s.points)
                        for s in chart.series)])


def verify_chart(chart: Chart, evidence: Evidence) -> list[str]:
    """Mark values that are not printed in the chart and check the interpretation.

    A value that Gemma calls exact but that is not in the PDF text can only have been
    read off the axis, so it is shown as approximate.
    """
    warnings = []
    printed = numbers(evidence.exact)
    if printed:
        doubtful = 0
        for point in (p for s in chart.series for p in s.points if not p.estimated):
            if any(n not in printed for n in numbers(point.value)):
                point.estimated = True
                doubtful += 1
        if doubtful:
            warnings.append(f"{doubtful} chart values are not printed in the chart; "
                            "marked as approximate")
    known = numbers(f"{chart_text(chart)}\n{evidence.text}\n{evidence.context}")
    if unknown := [n for n in numbers(chart.interpretation) if n not in known]:
        warnings.append("chart interpretation uses calculated or unverified numbers: "
                        + ", ".join(unknown[:10]))
    return warnings


class VisualInterpreter:
    """Classify a picture, then extract it with a prompt made for its kind."""

    def __init__(self, gemma: GemmaClient, tables: TableBuilder) -> None:
        self._gemma = gemma
        self._tables = tables

    async def interpret(self, el: Element, crop: Image.Image, runs: list[TextRun],
                        context: str = "") -> None:
        """Fill ``el.content`` with a link to the image plus its interpretation.

        Each step has a fallback: a failed extraction becomes a description, a failed
        description becomes plain text. The original crop is always linked, and known
        text that the interpretation lacks is listed, so no detail is dropped.

        Args:
            el: Picture or chart element.
            crop: Image of the region.
            runs: Text-layer content of the region, empty for scans.
            context: Result of :func:`describe_context`.
        """
        evidence = gather_evidence(el, runs, context)
        await self._classify(el, crop)
        title = description = body = ""
        for step in (self._extract, self._describe, self._describe_plainly):
            try:
                result = await step(el, crop, runs, evidence)
            except ModelError as exc:
                logger.warning("%s: %s failed: %s", el.id, step.__name__.strip("_"), exc)
                if step == self._extract:
                    el.warnings.append(f"{el.kind} content could not be extracted; "
                                       "described instead")
                continue
            if result is None:
                continue
            title, description, body = result
            el.content_source = el.content_source or "gemma"
            break
        else:
            el.warnings.append("the image could not be interpreted; only the image and its "
                               "text were kept")
            if evidence.data:
                body = evidence.data.repair().to_markdown()
                el.content_source = "nemotron"
        title = " ".join(_clean(title).split())
        parts = [f"![{_alt_text(el, title, description)}](<{el.asset}>)"]
        if title and title != el.caption:
            parts.append(f"**{title.strip('*')}**")
        if body:
            parts.append(body)
        shown = "\n".join([*parts[1:], el.caption or ""])
        if lost := missing_lines(evidence.text, shown):
            parts.append("**Other text in the image:**\n\n"
                         + "\n".join(f"- {line}" for line in lost))
        el.content = "\n\n".join(parts)

    async def _classify(self, el: Element, crop: Image.Image) -> None:
        """Set ``el.kind``, falling back to what Nemotron's label suggests."""
        if el.source == "shape_layer":
            el.kind = "flowchart"  # its connected boxes were found in the PDF itself
            return
        try:
            el.kind = (await self._gemma.ask_json(_CLASSIFY, crop, VisualKind)).kind
        except ModelError as exc:
            logger.warning("%s: classification failed: %s", el.id, exc)
            el.kind = "diagram"
        if el.category is Category.CHART and el.kind not in _CHART_LIKE:
            el.kind = "chart"

    async def _ask_complete(self, prompt: str, crop: Image.Image, schema: type[SchemaT],
                            evidence: Evidence, text_of: Callable[[SchemaT], str]) -> SchemaT:
        """Ask for an extraction and ask again, once, if known text is missing from it."""
        answer = await self._gemma.ask_json(prompt, crop, schema)
        score = coverage(evidence.text, text_of(answer))
        if score >= _MIN_COVERAGE:
            return answer
        lost = missing_lines(evidence.text, text_of(answer))
        logger.info("%s covers %.0f%% of the known text; asking again", schema.__name__,
                    score * 100)
        try:
            second = await self._gemma.ask_json(
                prompt + _INCOMPLETE.format("\n".join(lost[:40])), crop, schema)
        except ModelError:
            return answer
        return second if coverage(evidence.text, text_of(second)) > score else answer

    async def _extract(self, el: Element, crop: Image.Image, runs: list[TextRun],
                       evidence: Evidence) -> tuple[str, str, str] | None:
        """Extract tables, charts and flow charts; return ``None`` for other pictures."""
        if el.kind == "decorative" and not evidence.text:
            return "", "", ""
        if el.kind == "table":
            if await self._tables.build(el, crop, runs):
                return "", "", el.content or ""
            el.content_source = None
        elif el.kind == "chart":
            chart = await self._ask_complete(_CHART + evidence.hint(), crop, Chart, evidence,
                                             chart_text)
            if any(s.points for s in chart.series):
                el.warnings.extend(verify_chart(chart, evidence))
                el.data = chart.model_dump()
                return chart.title, chart.interpretation, render_chart(chart)
        elif el.kind in ("flowchart", "diagram"):
            flow = await self._ask_complete(_FLOW + evidence.hint(), crop, Flowchart, evidence,
                                            flowchart_text)
            if len(flow.nodes) > 1 and flow.edges:
                diagram, warnings = render_flowchart(flow)
                el.warnings.extend(warnings)
                el.data = flow.model_dump()
                body = f"{diagram}\n\n**Description:** {_clean(flow.description)}"
                return flow.title, flow.description, body
        return None

    async def _describe(self, el: Element, crop: Image.Image, _runs: list[TextRun],
                        evidence: Evidence) -> tuple[str, str, str]:
        """Describe the picture with a prompt focused on its kind."""
        prompt = _DESCRIBE.format(focus=_FOCUS[el.kind or "diagram"]) + evidence.hint()
        answer = await self._gemma.ask_json(prompt, crop, Description)
        if not answer.description.strip():
            raise ModelError("empty description")
        el.data = answer.model_dump()
        known = numbers("\n".join([evidence.text, evidence.context, *answer.visible_text]))
        unknown = [n for n in numbers(answer.description) if n not in known]
        if evidence.exact and unknown:
            el.warnings.append("description uses numbers not found in the document text: "
                               + ", ".join(unknown[:10]))
        parts = [f"**Description:** {_clean(answer.description)}"]
        if lines := list(dict.fromkeys(" ".join(t.split()) for t in answer.visible_text)):
            parts.append("**Text in the image:**\n\n"
                         + "\n".join(f"- {line}" for line in lines if line))
        if el.kind == "chart" and evidence.data:
            parts.insert(0, evidence.data.repair().to_markdown())
        return answer.title, answer.description, "\n\n".join(parts)

    async def _describe_plainly(self, el: Element, crop: Image.Image, _runs: list[TextRun],
                                evidence: Evidence) -> tuple[str, str, str]:
        """Last resort without a JSON schema, which small models find easier."""
        reply = await self._gemma.ask(_FALLBACK + evidence.hint(), crop)
        text = _clean(reply.text)
        if not text or reply.truncated:
            raise ModelError("no usable description")
        body = f"**Description:** {text}"
        if evidence.data:
            body = f"{evidence.data.repair().to_markdown()}\n\n{body}"
        return "", text, body
