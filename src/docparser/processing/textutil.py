"""Small text helpers used to compare model output with source text."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

_TOKEN = re.compile(r"\w+(?:[.,]\w+)*")
_NUMBER = re.compile(r"(?<![\w.,])-?\d+(?:[.,]\d+)*")
_MARKUP = re.compile(r"</?[a-zA-Z][^>]*>|\\[a-zA-Z]+\*?")
_MINUS = str.maketrans({"\u2212": "-", "\u2013": "-", "\u2011": "-"})


def _plain(text: str) -> str:
    """Drop HTML and LaTeX commands and unify Unicode variants of a character."""
    return unicodedata.normalize("NFKC", _MARKUP.sub(" ", text)).translate(_MINUS).lower()


def tokens(text: str) -> Counter[str]:
    """Return lower-case word and number tokens."""
    return Counter(_TOKEN.findall(_plain(text)))


def numbers(text: str) -> Counter[str]:
    """Return stand-alone numbers, keeping minus signs and separators."""
    return Counter(_NUMBER.findall(_plain(text)))


def coverage(source: str, output: str) -> float:
    """Return the share of tokens in ``source`` that also occur in ``output``."""
    wanted = tokens(source)
    total = sum(wanted.values())
    return sum((wanted & tokens(output)).values()) / total if total else 1.0


def missing_lines(source: str, output: str, min_share: float = 0.0) -> list[str]:
    """Return distinct source lines with tokens that are absent from ``output``.

    Args:
        min_share: Report a line only if more than this share of its tokens is absent.
    """
    present = tokens(output)
    missing = []
    for line in source.splitlines():
        line, wanted = line.strip(), tokens(line)
        absent = sum(t not in present for t in wanted)
        if absent and line not in missing and absent / len(wanted) > min_share:
            missing.append(line)
    return missing
