"""Convert Office documents to PDF with LibreOffice."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from docparser.core.config import Settings
from docparser.core.exceptions import ConversionError

logger = logging.getLogger(__name__)

SUPPORTED = {".pdf", ".docx", ".pptx"}


def find_soffice(configured: Path | None) -> str:
    """Locate the LibreOffice executable or raise :class:`ConversionError`."""
    candidates: list[str | None] = [str(configured)] if configured else [
        shutil.which("soffice"),
        shutil.which("libreoffice"),
        os.path.expandvars(r"%ProgramFiles%\LibreOffice\program\soffice.exe"),
        "/Applications/LibreOffice.app/Contents/MacOS/soffice",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    raise ConversionError(
        "LibreOffice was not found. Install it or set DOCPARSER_SOFFICE_PATH."
    )


def convert_to_pdf(source: Path, out_dir: Path, settings: Settings) -> Path:
    """Convert an Office document to PDF with headless LibreOffice.

    A private user profile is used so parallel conversions, or a LibreOffice
    window the user already has open, do not block each other.
    """
    soffice = find_soffice(settings.soffice_path)
    with tempfile.TemporaryDirectory(prefix="docparser_lo_", ignore_cleanup_errors=True) as profile:
        command = [
            soffice, f"-env:UserInstallation={Path(profile).as_uri()}", "--headless",
            "--norestore", "--convert-to", "pdf", "--outdir", str(out_dir), str(source),
        ]
        try:
            done = subprocess.run(command, capture_output=True, text=True, errors="replace",
                                  timeout=settings.conversion_timeout_s, check=False)
        except subprocess.TimeoutExpired as exc:
            raise ConversionError(f"LibreOffice timed out converting {source.name}") from exc
    target = out_dir / f"{source.stem}.pdf"
    if done.returncode != 0 or not target.is_file():
        raise ConversionError(f"LibreOffice failed on {source.name}: {done.stderr.strip()[:500]}")
    logger.info("Converted %s to PDF", source.name)
    return target
