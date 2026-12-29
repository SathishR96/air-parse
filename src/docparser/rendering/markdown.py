"""Assembly of page elements into Markdown that follows the page layout."""

from __future__ import annotations

import re

from docparser.core.config import Settings
from docparser.core.schemas import HEADINGS, Category, Element, PageResult
from docparser.processing.layout import Block, build_blocks
from docparser.processing.tables import parse_table

_BULLET = re.compile(r"^\s*(?:[-*+\u2022\u25cf\u25cb\u25e6\u25aa\u25a0\u2023\u2043\u2013]|\uf0b7)\s+")
_ORDERED = re.compile(r"^\s*(\d{1,9}[.)])\s+")
_MATH = re.compile(r"\$|\\\(|\\\[|\\begin\{")
_PAGE_BREAK = '<div style="page-break-after: always"></div>'


class MarkdownRenderer:
    """Render pages, using boxes to place content in rows and columns."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def document(self, pages: list[PageResult]) -> str:
        """Join rendered pages with explicit page breaks."""
        return f"\n\n{_PAGE_BREAK}\n\n".join(p.markdown.strip() for p in pages) + "\n"

    def page(self, page: PageResult) -> str:
        """Render one page."""
        elements = page.elements
        if not self._settings.include_headers_footers:
            hidden = (Category.PAGE_HEADER, Category.PAGE_FOOTER)
            elements = [e for e in elements if e.category not in hidden]
        parts = [f"<!-- page {page.number} -->"]
        if page.continues_previous:
            parts.append("<!-- paragraph continues from previous page -->")
        parts += [self._block(block) for block in build_blocks(elements)]
        return self._merge_lists(parts) + "\n"

    def _block(self, block: Block) -> str:
        """Render a block, placing several columns side by side."""
        rendered = [self._stack(column.elements) for column in block]
        if len(block) == 1 or self._settings.column_mode == "linear":
            return "\n\n".join(rendered)
        # Column edges sit in the middle of each gutter; widths are shares of the block.
        edges = [block[0].x0, *((a.x1 + b.x0) / 2 for a, b in zip(block, block[1:])),
                 block[-1].x1]
        total = max(edges[-1] - edges[0], 1e-6)
        cells = [f'<td width="{(b - a) / total:.0%}" valign="top">\n\n{text}\n\n</td>'
                 for a, b, text in zip(edges, edges[1:], rendered)]
        return "<table>\n<tr>\n" + "\n".join(cells) + "\n</tr>\n</table>"

    def _stack(self, elements: list[Element]) -> str:
        """Render vertically stacked elements, keeping list nesting valid."""
        parts, level = [], -1
        for el in elements:
            if el.category is Category.LIST_ITEM:
                level = min(el.indent, level + 1)  # deeper jumps would become code blocks
                parts.append(self._list_item(el, level))
            else:
                level = -1
                parts.append(self._element(el))
        return self._merge_lists(parts)

    @staticmethod
    def _merge_lists(parts: list[str]) -> str:
        """Join parts with blank lines, but keep consecutive list items tight."""
        def is_item(text: str) -> bool:
            return bool(re.match(r"\s*(?:<!-- bbox.*?-->)?(?:- |\d+[.)] )", text))

        out = ""
        for part in filter(str.strip, parts):
            tight = out and is_item(part) and is_item(out[out.rfind("\n\n") + 2 if "\n\n" in out
                                                         else 0:])
            out += ("\n" if tight else "\n\n" if out else "") + part
        return out

    def _list_item(self, el: Element, level: int) -> str:
        """Render a list item, which may hold several lines or bullets."""
        pad, lines = "    " * level, []
        for line in filter(str.strip, el.text.splitlines()):
            nested = "    " * ((len(line) - len(line.lstrip())) // 2) if lines else ""
            if _BULLET.match(line):
                lines.append(f"{pad}{nested}- {_BULLET.sub('', line)}")
            elif match := _ORDERED.match(line):
                lines.append(f"{pad}{nested}{match.group(1)} {_ORDERED.sub('', line)}")
            elif lines:
                lines.append(f"{pad}  {line.strip()}")
            else:
                lines.append(f"{pad}- {line.strip()}")
        return "\n".join(lines)

    def _element(self, el: Element) -> str:
        """Render any element other than a list item."""
        text = el.content if el.content is not None else self._text(el)
        if not text.strip():
            return ""
        if el.align != "left":
            text = f'<div align="{el.align}">\n\n{text}\n\n</div>'
        if el.continues:
            text = f"<!-- table continues {el.continues} from the previous page -->\n\n{text}"
        if self._settings.emit_bbox_comments:
            text = f"<!-- bbox {el.id} {el.category.value} {el.bbox.permille()} -->\n{text}"
        return text

    @staticmethod
    def _text(el: Element) -> str:
        """Render the text of a non-visual element."""
        text = el.text.strip()
        if not text:
            return ""
        if el.category in HEADINGS:
            title = " ".join(re.sub(r"^#+\s*", "", text).split())
            return f"{'#' * (el.heading_level or 2)} {title}"
        if el.category is Category.FORMULA and not _MATH.search(text):
            return f"$$\n{text}\n$$"
        if el.category is Category.CAPTION and "*" not in text and "\n" not in text:
            return f"*{text}*"
        if el.category is Category.TOC:
            table = parse_table(text)
            return table.to_markdown() if table else "  \n".join(text.splitlines())
        return "&emsp;" * (el.indent * 2) + text
