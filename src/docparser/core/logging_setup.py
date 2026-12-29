"""Logging configuration with document and page context on every record."""

from __future__ import annotations

import logging
import logging.handlers
from contextvars import ContextVar
from pathlib import Path

document_ctx: ContextVar[str] = ContextVar("document", default="-")
page_ctx: ContextVar[str] = ContextVar("page", default="-")

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | doc=%(document)s page=%(page)s | %(message)s"


class ContextFilter(logging.Filter):
    """Attach the current document name and page number to each log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.document = document_ctx.get()
        record.page = page_ctx.get()
        return True


def configure_logging(level: str = "INFO", log_dir: Path | None = Path("logs")) -> None:
    """Send package logs to the console and, optionally, a rotating file.

    Args:
        level: Name of the minimum level to log.
        log_dir: Directory for ``docparser.log``; ``None`` disables the file.
    """
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(
            logging.handlers.RotatingFileHandler(
                log_dir / "docparser.log", maxBytes=10_000_000, backupCount=5, encoding="utf-8"
            )
        )
    logger = logging.getLogger("docparser")
    logger.setLevel(level.upper())
    logger.propagate = False
    for old in list(logger.handlers):
        logger.removeHandler(old)
        old.close()
    for handler in handlers:
        handler.setFormatter(logging.Formatter(_FORMAT))
        handler.addFilter(ContextFilter())
        logger.addHandler(handler)
