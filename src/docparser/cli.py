"""Command line interface."""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

from pydantic import ValidationError

from docparser.core.config import Settings
from docparser.core.exceptions import DocParserError
from docparser.core.logging_setup import configure_logging
from docparser.ingestion.converter import SUPPORTED
from docparser.pipeline import DocumentParser

logger = logging.getLogger(__name__)


def _collect(inputs: list[Path]) -> list[tuple[Path, Path]]:
    """Expand folders into supported files, paired with their relative subfolder.

    Subfolders are mirrored in the output so equal file names do not collide.
    """
    files: list[tuple[Path, Path]] = []
    for item in inputs:
        if item.is_dir():
            files += sorted((p, p.parent.relative_to(item)) for p in item.rglob("*") if p.suffix.lower() in SUPPORTED
                            and not p.name.startswith("~$"))  # Office lock files
        else:
            files.append((item, Path()))
    return files


async def _run(files: list[tuple[Path, Path]], output: Path, settings: Settings) -> int:
    """Parse files one after another; pages within a file run in parallel."""
    failed = 0
    async with DocumentParser(settings) as parser:
        await parser.check_endpoints()
        for path, subfolder in files:
            try:
                result = await parser.parse(path, output / subfolder)
            except DocParserError as exc:
                failed += 1
                logger.error("%s failed: %s", path.name, exc)
            except Exception:  # one broken file must not stop the batch
                failed += 1
                logger.exception("%s failed unexpectedly", path.name)
            else:
                print(f"{path.name}: {len(result.pages)} pages, "
                      f"{len(result.warnings)} warnings -> {result.output_dir}")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    """Run the CLI.

    Returns:
        0 on success, 1 if a document failed, 2 for setup problems.
    """
    parser = argparse.ArgumentParser(prog="docparser", description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="PDF, DOCX or PPTX files, or folders")
    parser.add_argument("-o", "--output", type=Path, default=Path("output"))
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    files = _collect(args.inputs)
    if not files:
        logger.error("No PDF, DOCX or PPTX files found")
        return 2
    try:
        return asyncio.run(_run(files, args.output, Settings()))
    except (DocParserError, ValidationError) as exc:
        logger.error("%s", exc)
        return 2
