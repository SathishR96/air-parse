"""Table model, parsers and the Gemma-backed table reconstruction."""

from __future__ import annotations

import html
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from html.parser import HTMLParser

from PIL import Image

from docparser.clients.gemma import GemmaClient
from docparser.core.config import Settings
from docparser.core.exceptions import ModelError
from docparser.core.schemas import Align, Element, TextRun
from docparser.processing.textutil import coverage, missing_lines, numbers, tokens

logger = logging.getLogger(__name__)

_MIN_ORDER = 0.95        # share of cells whose position must match the PDF
_MIN_STRUCTURE = 0.6     # neighbouring cells on which both models should agree
_CHARS_PER_TOKEN = 2.0   # cautious estimate for HTML full of numbers
_SUPERSCRIPT = str.maketrans("0123456789+-", "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076"
                             "\u2077\u2078\u2079\u207a\u207b")
_SUBSCRIPT = str.maketrans("0123456789+-", "\u2080\u2081\u2082\u2083\u2084\u2085\u2086"
                           "\u2087\u2088\u2089\u208a\u208b")

_PROMPT = """The image is one table cropped from a document page. Rebuild it exactly.

Table read by an OCR model (it may contain structure errors):
<ocr>
{ocr}
</ocr>
{layer}
Rules:
- The image decides rows, columns, merged cells and alignment. Use the text above for spelling.
- Output only one <table>...</table> using <tr>, <th> and <td>.
- Use rowspan and colspan for merged cells. Do not repeat merged text.
- Use <th> only for header cells.
- Add align="center" or align="right" to a cell when its text is aligned that way.
- Keep empty cells as <td></td>. Use <br> for line breaks inside a cell.
- Copy every value exactly. Do not add, translate, round, summarise or omit anything.
{feedback}"""


@dataclass
class Cell:
    """One table cell."""

    text: str = ""
    header: bool = False
    rowspan: int = 1
    colspan: int = 1
    align: Align | None = None


@dataclass
class Table:
    """A table as rows of cells, where spans follow HTML semantics."""

    rows: list[list[Cell]] = field(default_factory=list)

    def grid(self) -> dict[tuple[int, int], Cell] | None:
        """Map every ``(row, column)`` to its cell, or ``None`` if cells collide."""
        filled: dict[tuple[int, int], Cell] = {}
        for r, row in enumerate(self.rows):
            c = 0
            for cell in row:
                while (r, c) in filled:
                    c += 1
                for i in range(cell.rowspan):
                    for j in range(cell.colspan):
                        if (r + i, c + j) in filled:
                            return None
                        filled[r + i, c + j] = cell
                c += cell.colspan
        return filled

    @property
    def width(self) -> int:
        """Number of grid columns; 0 when cells collide."""
        return max((c + 1 for _, c in self.grid() or {}), default=0)

    def is_rectangular(self) -> bool:
        """Return whether spans resolve to a grid with no holes or overlaps."""
        filled = self.grid()
        if not filled:
            return False
        height = max(r for r, _ in filled) + 1
        return height == len(self.rows) and len(filled) == height * self.width

    def repair(self) -> "Table":
        """Fix harmless defects in place: spans past the last row and short rows.

        Only empty cells are ever added, so no value can change.
        """
        for r, row in enumerate(self.rows):
            for cell in row:
                cell.rowspan = min(cell.rowspan, len(self.rows) - r)
        filled = self.grid()
        if filled:
            width = self.width
            for r, row in enumerate(self.rows):
                holes = [c for c in range(width) if (r, c) not in filled]
                # Holes can only be at the end of a row, because cells flow leftwards.
                row.extend(Cell(header=bool(row) and all(c.header for c in row)) for _ in holes)
        return self

    def neighbours(self) -> set[tuple[str, str, str]]:
        """Return pairs of adjacent cell texts, which describe the structure."""
        filled = self.grid() or {}
        pairs = set()
        for (r, c), cell in filled.items():
            for way, other in (("right", filled.get((r, c + 1))), ("down", filled.get((r + 1, c)))):
                if other is not None and other is not cell and cell.text and other.text:
                    pairs.add((way, _key(cell.text), _key(other.text)))
        return pairs

    def plain_text(self) -> str:
        """Return all cell text, used for comparisons."""
        return "\n".join(c.text for row in self.rows for c in row)

    def to_markdown(self) -> str:
        """Render as a pipe table, or HTML when Markdown cannot express it."""
        cells = [c for row in self.rows for c in row]
        simple = (self.is_rectangular() and all(c.rowspan == c.colspan == 1 for c in cells)
                  and all(c.header for c in self.rows[0])
                  and not any(c.header for row in self.rows[1:] for c in row))
        return self._to_pipe() if simple else self._to_html()

    def _to_pipe(self) -> str:
        def line(values: list[str]) -> str:
            return "| " + " | ".join(values) + " |"

        def rule(index: int) -> str:
            votes = [row[index].align for row in self.rows[1:] or self.rows]
            align = max(set(votes), key=votes.count)
            return {"center": ":---:", "right": "---:", "left": ":---"}.get(align or "", "---")

        def text(cell: Cell) -> str:
            return cell.text.replace("<", "&lt;").replace("|", "\\|").replace("\n", "<br>")

        body = [line([text(c) for c in row]) for row in self.rows]
        return "\n".join([body[0], line([rule(i) for i in range(len(self.rows[0]))]), *body[1:]])

    def _to_html(self) -> str:
        out = ["<table>"]
        for row in self.rows:
            out.append("<tr>")
            for c in row:
                tag = "th" if c.header else "td"
                attrs = "".join(f' {k}="{v}"' for k, v in (
                    ("rowspan", c.rowspan if c.rowspan > 1 else None),
                    ("colspan", c.colspan if c.colspan > 1 else None),
                    ("align", c.align)) if v)
                body = html.escape(c.text, quote=False).replace("\n", "<br>")
                body = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", body)
                out.append(f"<{tag}{attrs}>{body}</{tag}>")
            out.append("</tr>")
        return "\n".join([*out, "</table>"])


def _key(text: str) -> str:
    """Reduce text to its tokens, for tolerant equality checks."""
    return " ".join(tokens(text).elements())


class _HtmlTableParser(HTMLParser):
    """Collect the cells of the first table in an HTML fragment."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[Cell]] = []
        self._cell: Cell | None = None
        self._script: dict[int, int] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self._cell = None
            self.rows.append([])
        elif tag in ("td", "th"):
            values = dict(attrs)
            align = (values.get("align") or "").lower()
            if not align:
                style = re.search(r"text-align:\s*(\w+)", values.get("style") or "")
                align = style.group(1).lower() if style else ""
            self._cell = Cell(header=tag == "th", rowspan=_span(values.get("rowspan")),
                              colspan=_span(values.get("colspan")),
                              align=align if align in ("left", "center", "right") else None)
            if not self.rows:
                self.rows.append([])
            self.rows[-1].append(self._cell)
        elif self._cell is None:
            return
        elif tag in ("br", "p", "li", "div"):
            self._cell.text += "\x00"
        elif tag in ("b", "strong"):
            self._cell.text += "**"
        elif tag in ("sup", "sub"):
            self._script = _SUPERSCRIPT if tag == "sup" else _SUBSCRIPT

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th", "tr"):
            self._cell, self._script = None, None
        elif tag in ("sup", "sub"):
            self._script = None
        elif tag in ("b", "strong") and self._cell:
            self._cell.text += "**"

    def handle_data(self, data: str) -> None:
        if self._cell:
            self._cell.text += data.translate(self._script) if self._script else data


def _span(value: str | None) -> int:
    """Parse a span attribute, limited to sane sizes."""
    return min(max(int(value), 1), 200) if value and value.isdigit() else 1


def parse_html(text: str) -> Table | None:
    """Parse the first complete ``<table>`` found in ``text``."""
    match = re.search(r"<table.*?</table>", text, re.DOTALL | re.IGNORECASE)
    if not match:
        return None
    parser = _HtmlTableParser()
    parser.feed(match.group(0))
    parser.close()
    for row in parser.rows:
        for cell in row:
            lines = " ".join(cell.text.split()).split("\x00")
            cell.text = "\n".join(line.strip() for line in lines if line.strip())
            cell.text = cell.text.replace("****", "")  # empty or back-to-back bold tags
    rows = [row for row in parser.rows if row]
    return Table(rows) if rows else None


def parse_pipe(text: str) -> Table | None:
    """Parse a Markdown pipe table."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("|")]
    if len(lines) < 2 or not re.fullmatch(r"[|:\-\s]+", lines[1]):
        return None
    rows = [[Cell(c.strip().replace("\\|", "|").replace("<br>", "\n"), header=i == 0)
             for c in re.split(r"(?<!\\)\|", re.sub(r"(?<!\\)\|$", "", ln[1:]))]
            for i, ln in enumerate(lines) if i != 1]
    return Table(rows)


def _braced(text: str, start: int) -> tuple[str, int]:
    """Read a ``{...}`` group at or after ``start``; return its body and end index."""
    start = text.find("{", start)
    if start < 0:
        return "", len(text)
    depth = 0
    for i in range(start, len(text)):
        if text[i] in "{}" and (i == 0 or text[i - 1] != "\\"):
            depth += 1 if text[i] == "{" else -1
            if depth == 0:
                return text[start + 1:i], i + 1
    return text[start + 1:], len(text)


def _latex_cell(raw: str) -> Cell:
    """Convert one LaTeX cell, unwrapping ``multicolumn`` and ``multirow``."""
    cell, raw = Cell(), raw.strip()
    while match := re.match(r"\\multi(column|row)\s*(?=[{\[])", raw):
        count, pos = _braced(raw, match.end())
        spec, pos = _braced(raw, pos) if raw[pos:pos + 1] == "{" else ("", raw.find("{", pos))
        body, end = _braced(raw, max(pos, 0))
        size = re.search(r"\d+", count)
        span = _span(size.group(0) if size else None)
        if match.group(1) == "column":
            cell.colspan = span
            cell.align = {"c": "center", "r": "right", "l": "left"}.get(spec.strip("| ")[:1])
        else:
            cell.rowspan = span
        raw = (body + raw[end:]).strip()
    raw = re.sub(r"\\textbf\{([^{}]*)\}", r"**\1**", raw)
    raw = re.sub(r"\\(?:textit|emph|underline|text|makecell|shortstack)\{([^{}]*)\}", r"\1", raw)
    raw = re.sub(r"\s*(?:\\\\|\\newline\b|<br\s*/?>)\s*", "\n", raw)
    cell.text = re.sub(r"\\([&%_#${}])", r"\1", raw).strip()
    return cell


def _split_top_level(text: str, pattern: str) -> list[str]:
    """Split on ``pattern`` wherever it occurs outside braces."""
    parts, depth, last, i = [], 0, 0, 0
    separator = re.compile(pattern)
    while i < len(text):
        if depth == 0 and (match := separator.match(text, i)):
            parts.append(text[last:i])
            last = i = match.end()
            continue
        if text[i] == "\\":
            i += 2
            continue
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i += 1
    return [*parts, text[last:]]


def parse_latex(text: str) -> Table | None:
    """Parse a LaTeX ``tabular``, the format Nemotron uses for tables."""
    match = re.search(r"\\begin\{tabular\}", text)
    if not match:
        return None
    _, start = _braced(text, match.end())
    end = text.rfind("\\end{tabular}")
    body = text[start:end if end > start else len(text)]
    body = re.sub(r"\\(?:hline|toprule|midrule|bottomrule)\b|\\c(?:line|midrule)"
                  r"(?:\([^)]*\))?\{[^}]*\}", "", body)
    rows: list[list[Cell]] = []
    covered: dict[int, int] = {}  # column -> rows still covered by a rowspan above
    for raw_row in _split_top_level(body, r"\\\\(?:\[[^\]]*\])?"):
        if not raw_row.strip():
            continue
        row, col, still = [], 0, dict(covered)
        for cell in map(_latex_cell, _split_top_level(raw_row, "&")):
            # LaTeX leaves an empty placeholder under a multirow; HTML has no cell there.
            if still.get(col, 0) and not cell.text:
                col += cell.colspan
                continue
            row.append(cell)
            for c in range(col, col + cell.colspan):
                still[c] = 0
                covered[c] = cell.rowspan
            col += cell.colspan
        covered = {c: n - 1 for c, n in covered.items() if n > 1}
        rows.append(row)
    if not rows:
        return None
    depth = max((c.rowspan for c in rows[0]), default=1)
    for row in rows[:depth]:  # tabular does not mark headers; the first row is the convention
        for cell in row:
            cell.header = True
    return Table(rows)


def parse_table(text: str) -> Table | None:
    """Parse a table from LaTeX, HTML or a pipe table."""
    return parse_latex(text) or parse_html(text) or parse_pipe(text)


def rows_text(runs: list[TextRun]) -> str:
    """Write text-layer runs as visual rows, with ``|`` between separate runs."""
    rows: list[list[TextRun]] = []
    for run in sorted(runs, key=lambda r: (r.bbox.y0 + r.bbox.y1, r.bbox.x0)):
        middle = (run.bbox.y0 + run.bbox.y1) / 2
        if rows and rows[-1][0].bbox.y0 <= middle <= rows[-1][0].bbox.y1:
            rows[-1].append(run)
        else:
            rows.append([run])
    return "\n".join(" | ".join(r.text for r in sorted(row, key=lambda r: r.bbox.x0))
                     for row in rows)


def order_score(table: Table, runs: list[TextRun]) -> float:
    """Compare cell positions with the PDF: rows left to right, columns downwards.

    Only texts that occur once in the table and once in the PDF are compared, so the
    match is certain. Returns the share of neighbouring pairs in the right order.
    """
    counts = Counter(_key(r.text) for r in runs)
    where = {_key(r.text): r.bbox for r in runs if counts[_key(r.text)] == 1}
    cells = Counter(_key(c.text) for row in table.rows for c in row)
    grid = {at: _key(cell.text) for at, cell in (table.grid() or {}).items()}
    grid = {at: key for at, key in grid.items() if key and key in where and cells[key] == 1}
    good = total = 0
    for axis in (0, 1):
        last: dict[int, str] = {}
        for at in sorted(grid, key=lambda p: (p[axis], p[1 - axis])):
            key, line = grid[at], at[axis]
            previous = last.get(line)
            if previous and previous != key:
                a, b = where[previous], where[key]
                total += 1
                good += (a.x0 + a.x1 < b.x0 + b.x1) if axis == 0 else (a.y0 + a.y1 < b.y0 + b.y1)
            last[line] = key
    return good / total if total else 1.0


@dataclass
class Check:
    """Result of comparing a table with the source text."""

    valid: bool
    agreement: float
    order: float
    missing: list[str]
    invented: list[str]

    def passed(self, threshold: float) -> bool:
        """Return whether the table can be used without a warning."""
        return (self.valid and not self.missing and not self.invented
                and self.agreement >= threshold and self.order >= _MIN_ORDER)

    def rank(self) -> tuple[bool, bool, float]:
        """Sort key: usable grid first, then exact numbers, then overall agreement."""
        return (self.valid, not self.missing and not self.invented,
                min(self.agreement, self.order))

    def problems(self) -> str:
        """Describe the defects, for the retry prompt and for warnings."""
        found = []
        if not self.valid:
            found.append("rows have different column counts")
        if self.missing:
            found.append(f"numbers missing: {', '.join(self.missing[:15])}")
        if self.invented:
            found.append(f"numbers not in the source: {', '.join(self.invented[:15])}")
        if self.order < _MIN_ORDER:
            found.append("some values are in the wrong row or column")
        if not found:
            found.append(f"only {self.agreement:.0%} of the words match the source")
        return "; ".join(found)


def check_table(table: Table, reference: str, runs: list[TextRun]) -> Check:
    """Check a table's grid, words, numbers and cell order against the source."""
    text = table.plain_text()
    wanted, got = numbers(reference), numbers(text)
    return Check(valid=table.is_rectangular(),
                 agreement=min(coverage(reference, text), coverage(text, reference)),
                 order=order_score(table, runs),
                 missing=list((wanted - got).elements()),
                 invented=list((got - wanted).elements()))


def _similarity(a: Table, b: Table) -> float:
    """Return how far two tables agree on which cells are neighbours (0..1)."""
    left, right = a.neighbours(), b.neighbours()
    return 2 * len(left & right) / (len(left) + len(right)) if left and right else 1.0


class TableBuilder:
    """Rebuild tables with Gemma and check them against the source text."""

    def __init__(self, gemma: GemmaClient, settings: Settings) -> None:
        self._gemma = gemma
        self._threshold = settings.table_min_agreement
        self._max_tokens = settings.gemma_max_tokens

    async def build(self, el: Element, crop: Image.Image, runs: list[TextRun]) -> bool:
        """Fill ``el.content`` with the most trustworthy version of the table.

        Gemma's table is used when it is a valid grid, has exactly the source numbers,
        and agrees with the source on words and positions. If not, Gemma is told what
        was wrong and tries once more. After that the best candidate, including
        Nemotron's own table, is used, and any remaining problem is recorded.

        Args:
            el: Table element; ``text`` holds Nemotron's version.
            crop: Image of the table.
            runs: Text-layer content of the region, empty for scans.

        Returns:
            Whether a table was produced at all.
        """
        layer = rows_text(runs)
        baseline = parse_table(el.text)
        if baseline:
            baseline.repair()
        reference = layer or (baseline.plain_text() if baseline else el.text)
        candidates: list[tuple[str, Table, Check]] = []
        if baseline and self._too_long(baseline, reference):
            logger.info("%s is too long for one Gemma answer", el.id)
            if not layer:
                el.warnings.append("table is too long for Gemma to review; not verified")
        else:
            candidates = await self._ask(el, crop, baseline, reference, layer, runs)
            if candidates and candidates[-1][2].passed(self._threshold) and reference:
                self._use(el, *candidates[-1], layer)
                return True
        if baseline:
            candidates.append(("nemotron", baseline, check_table(baseline, reference, runs)))
        if not candidates:
            text = el.text or layer
            el.content = f"```text\n{text}\n```" if text else ""
            el.content_source = "raw"
            el.warnings.append("table structure could not be rebuilt; kept the raw text")
            return False
        # On a tie the later candidate wins, which is Nemotron's table.
        source, table, check = max(reversed(candidates), key=lambda c: c[2].rank())
        if not reference:
            el.warnings.append("table could not be verified: no source text")
        elif not check.passed(self._threshold):
            el.warnings.append(f"table may contain errors: {check.problems()}")
        elif not layer and len(candidates) > 1:
            # Without a text layer the reference is Nemotron itself, so this is a dispute
            # between two models and not proof that either one is right.
            el.warnings.append("the two models read this table differently; used Nemotron's "
                               f"version. Gemma: {candidates[-2][2].problems()}")
        self._use(el, source, table, check, layer)
        return True

    def _too_long(self, baseline: Table, reference: str) -> bool:
        """Estimate whether the HTML answer would exceed Gemma's output limit."""
        cells = sum(len(row) for row in baseline.rows)
        return len(reference) / _CHARS_PER_TOKEN + cells * 5 > self._max_tokens

    async def _ask(self, el: Element, crop: Image.Image, baseline: Table | None, reference: str,
                   layer: str, runs: list[TextRun]) -> list[tuple[str, Table, Check]]:
        """Ask Gemma up to twice; the last candidate is the best one if it passed."""
        candidates: list[tuple[str, Table, Check]] = []
        feedback, dispute = "", False
        for _ in range(2):
            prompt = _PROMPT.format(
                ocr=el.text or "(none)", feedback=feedback,
                layer=f"\nExact text embedded in the PDF, row by row:\n<pdf>\n{layer}\n</pdf>\n"
                if layer else "")
            try:
                reply = await self._gemma.ask(prompt, crop)
            except ModelError as exc:
                el.warnings.append(f"table request failed: {exc}")
                break
            table = parse_html(reply.text)
            if table is None:
                if reply.truncated:  # greedy decoding would be cut off again
                    logger.warning("%s: Gemma's table was cut off", el.id)
                    break
                feedback = "\nYour previous answer had no complete <table>. Output only the table."
                continue
            check = check_table(table.repair(), reference, runs)
            candidates.append(("gemma", table, check))
            logger.info("%s table agreement=%.2f order=%.2f valid=%s number errors=%d", el.id,
                        check.agreement, check.order, check.valid,
                        len(check.missing) + len(check.invented))
            if not reference and check.valid:
                return candidates  # nothing to compare with, so a retry cannot help
            if not check.passed(self._threshold):
                feedback = (f"\nYour previous answer was rejected: {check.problems()}. "
                            "Look at the image again and correct this.")
                continue
            # With a text layer the positions are already verified. Without one, a second
            # opinion on the structure is all there is.
            dispute = (not runs and baseline is not None and baseline.is_rectangular()
                       and _similarity(table, baseline) < _MIN_STRUCTURE)
            if not dispute:
                return candidates
            feedback = ("\nCheck rows and columns again: another reader placed several values "
                        "in different cells. Follow the image.")
        if dispute:
            el.warnings.append("the two models disagree on which cells the values belong to")
        return candidates

    @staticmethod
    def _use(el: Element, source: str, table: Table, check: Check, layer: str) -> None:
        """Store the chosen table and list any source text that is not in it."""
        el.content, el.content_source = table.to_markdown(), source
        el.data = {"rows": len(table.rows), "columns": table.width,
                   "agreement": round(check.agreement, 3),
                   "cells": [[{"text": c.text, "header": c.header, "rowspan": c.rowspan,
                               "colspan": c.colspan} for c in row] for row in table.rows]}
        if lost := missing_lines(layer.replace(" | ", "\n"), table.plain_text()):
            el.warnings.append("some text in the table area is not in the table")
            el.content += "\n\n**Text not placed in the table:**\n\n" + "\n".join(
                f"- {line}" for line in lost)
