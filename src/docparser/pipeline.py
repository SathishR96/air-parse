"""End-to-end pipeline: document in, Markdown and JSON out."""

from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
import time
from pathlib import Path

from PIL import Image

from docparser.clients.gemma import GemmaClient
from docparser.clients.nemotron import NemotronParser
from docparser.core.config import Settings
from docparser.core.exceptions import DocumentError, ModelError
from docparser.core.logging_setup import document_ctx, page_ctx
from docparser.core.schemas import VISUALS, BBox, Category, DocumentResult, Element, PageResult
from docparser.ingestion.converter import SUPPORTED, convert_to_pdf
from docparser.ingestion.pdf import PdfSource, RenderedPage
from docparser.processing.flow_shapes import group_flowcharts
from docparser.processing.layout import absorb_nested, annotate, link_tables, recover_missing
from docparser.processing.review import LayoutReviewer
from docparser.processing.tables import TableBuilder
from docparser.processing.visuals import VisualInterpreter, describe_context
from docparser.rendering.markdown import MarkdownRenderer

logger = logging.getLogger(__name__)
_MIN_CROP_SIDE = 768


class DocumentParser:
    """Parse PDF, DOCX and PPTX files with Nemotron Parse and Gemma.

    Use as an async context manager::

        async with DocumentParser(Settings()) as parser:
            result = await parser.parse(Path("report.pdf"), Path("output"))
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._nemotron = NemotronParser(settings)
        self._gemma = GemmaClient(settings)
        self._tables = TableBuilder(self._gemma, settings)
        self._visuals = VisualInterpreter(self._gemma, self._tables)
        self._reviewer = LayoutReviewer(self._gemma)
        self._renderer = MarkdownRenderer(settings)

    async def __aenter__(self) -> "DocumentParser":
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def close(self) -> None:
        """Close both model clients."""
        await asyncio.gather(self._nemotron.client.close(), self._gemma.close())

    async def check_endpoints(self) -> None:
        """Fail early when an endpoint is down or serves another model."""
        await asyncio.gather(self._nemotron.client.check(), self._gemma.check())

    async def parse(self, source: Path, output_root: Path) -> DocumentResult:
        """Parse one document and write its results.

        Results go to ``<output_root>/<name>_<type>/``: ``document.md``,
        ``document.json``, one Markdown file and one raw Nemotron file per page, and
        the cropped images under ``assets/``.

        Raises:
            DocumentError: If the file cannot be read or converted.
            ModelError: If Nemotron fails on every page.
        """
        source = source.resolve()
        document_ctx.set(source.name)
        suffix = source.suffix.lower()
        if suffix not in SUPPORTED:
            raise DocumentError(f"Unsupported file type '{suffix}'; use {sorted(SUPPORTED)}")
        if not source.is_file():
            raise DocumentError(f"File not found: {source}")
        out = output_root.resolve() / f"{source.stem}_{suffix[1:]}"
        for name in ("assets", "pages"):  # leftovers of an earlier run would mix with this one
            if (out / "document.json").is_file():
                shutil.rmtree(out / name, ignore_errors=True)
            (out / name).mkdir(parents=True, exist_ok=True)

        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="docparser_") as tmp:
            pdf_path = source
            if suffix != ".pdf":
                pdf_path = await asyncio.to_thread(
                    convert_to_pdf, source, Path(tmp), self._settings)
            with await asyncio.to_thread(PdfSource, pdf_path, self._settings) as pdf:
                pages = await self._parse_pages(pdf, out)

        result = DocumentResult(source=source.name, output_dir=str(out), pages=pages)
        (out / "document.md").write_text(self._renderer.document(pages), encoding="utf-8")
        (out / "document.json").write_text(
            result.model_dump_json(indent=2, exclude={"output_dir"}), encoding="utf-8")
        logger.info("Finished %d pages in %.1fs with %d warnings",
                    len(pages), time.perf_counter() - started, len(result.warnings))
        return result

    async def _parse_pages(self, pdf: PdfSource, out: Path) -> list[PageResult]:
        """Run layout parsing on all pages, then the Gemma stages on all pages."""
        slots = asyncio.Semaphore(self._settings.page_concurrency)

        async def first(number: int) -> tuple[PageResult, bool]:
            async with slots:
                page_ctx.set(str(number))
                rendered = await asyncio.to_thread(pdf.load, number)
                return await self._layout_page(rendered, out)

        async def second(index: int) -> PageResult:
            async with slots:
                page_ctx.set(str(index + 1))
                # Rendering again is cheaper than holding every page image in memory.
                rendered = await asyncio.to_thread(pdf.load, index + 1)
                await self._enrich_page(pages[index], rendered, tails[index], out)
                return pages[index]

        numbers = range(1, pdf.page_count + 1)
        logger.info("Parsing %d pages", pdf.page_count)
        outcomes = await _gather([first(n) for n in numbers])
        if outcomes and not any(ok for _, ok in outcomes):
            raise ModelError("Nemotron Parse failed on every page; "
                             f"first error: {outcomes[0][0].warnings[0]}")
        pages = [page for page, _ in outcomes]
        # Copies, because pages are modified concurrently in the second stage.
        tails: list[list[Element] | None] = [None] + [
            [e.model_copy() for e in p.elements] for p in pages[:-1]]
        pages = await _gather([second(i) for i in range(len(pages))])
        link_tables(pages)
        for page in pages:
            page.markdown = self._renderer.page(page)
            # Page files sit one level below the assets folder.
            (out / "pages" / f"page_{page.number:04d}.md").write_text(
                page.markdown.replace("](<assets/", "](<../assets/"), encoding="utf-8")
        return pages

    async def _layout_page(self, rendered: RenderedPage, out: Path) -> tuple[PageResult, bool]:
        """Run Nemotron on a page; the flag tells whether the request succeeded."""
        image = rendered.image
        page = PageResult(number=rendered.number, width_px=image.width, height_px=image.height,
                          kind=rendered.kind)
        stem = out / "pages" / f"page_{rendered.number:04d}"
        if self._settings.keep_page_images:
            await asyncio.to_thread(image.save, stem.with_suffix(".png"))
        ok = True
        try:
            elements, raw, page.warnings = await self._nemotron.parse(image, rendered.number)
            stem.with_suffix(".nemotron.txt").write_text(raw, encoding="utf-8")
        except ModelError as exc:
            logger.error("Layout parsing failed: %s", exc)
            elements, ok = [], False
            page.warnings.append(f"layout parsing failed: {exc}")
        elements = recover_missing(
            absorb_nested(group_flowcharts(elements, rendered)), rendered)
        if not elements and not _is_blank(image):
            # Nothing is known about this page, so keep and describe the page itself.
            page.warnings.append("no layout found; the whole page is handled as an image")
            elements = [Element(id=f"p{rendered.number}full", order=0, source="fallback",
                                category=Category.PICTURE, bbox=BBox(x0=0, y0=0, x1=1, y1=1))]
        annotate(elements)
        page.elements = elements
        return page, ok

    async def _enrich_page(self, page: PageResult, rendered: RenderedPage,
                           previous: list[Element] | None, out: Path) -> None:
        """Rebuild tables, interpret images and review the layout."""
        async def handle(el: Element) -> None:
            crop = await asyncio.to_thread(_crop, rendered.image, el.bbox)
            el.asset = f"assets/{el.id}.png"
            await asyncio.to_thread(crop.save, out / el.asset)
            runs = rendered.runs_in(el.bbox)
            zoomed = await asyncio.to_thread(_enlarge, crop)
            if el.category is Category.TABLE:
                await self._tables.build(el, zoomed, runs)
                if el.warnings:  # let the reader check a doubtful table against its picture
                    el.content = f"{el.content}\n\n![Source image of the table](<{el.asset}>)"
            elif _is_blank(crop) and not runs and not el.text:
                el.kind, el.content = "decorative", f"![blank image](<{el.asset}>)"
            else:
                await self._visuals.interpret(el, zoomed, runs, contexts.get(el.id, ""))

        special = [e for e in page.elements
                   if e.category in VISUALS or e.category is Category.TABLE]
        # Read before the review starts, because the review joins paragraphs.
        contexts = {e.id: describe_context(e, page.elements)
                    for e in special if e.category in VISUALS}
        await _gather([*(handle(e) for e in special),
                       self._reviewer.review(page, rendered.image, previous)])
        for el in page.elements:
            for warning in el.warnings:
                logger.warning("%s: %s", el.id, warning)
        logger.info("Page done: %d elements, %d tables or images",
                    len(page.elements), len(special))


async def _gather(coroutines: list) -> list:
    """Run coroutines together and cancel the rest as soon as one fails."""
    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(c) for c in coroutines]
    except ExceptionGroup as group_error:
        raise group_error.exceptions[0] from group_error
    return [t.result() for t in tasks]


def _crop(image: Image.Image, box: BBox, pad: float = 0.006) -> Image.Image:
    """Cut a region out of the page with a small margin."""
    left, top = int((box.x0 - pad) * image.width), int((box.y0 - pad) * image.height)
    right, bottom = int((box.x1 + pad) * image.width), int((box.y1 + pad) * image.height)
    return image.crop((max(left, 0), max(top, 0), min(max(right, left + 2), image.width),
                       min(max(bottom, top + 2), image.height)))


def _enlarge(image: Image.Image) -> Image.Image:
    """Upscale small crops so that fine print survives the vision encoder."""
    scale = min(_MIN_CROP_SIDE / max(image.size), 4.0)
    if scale <= 1:
        return image
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def _is_blank(image: Image.Image) -> bool:
    """Return whether a page is a single colour, allowing for faint noise."""
    low, high = image.convert("L").resize((200, 200)).getextrema()
    return high - low < 12
