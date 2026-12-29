"""Exceptions raised by the parser."""


class DocParserError(Exception):
    """Base class for every error raised on purpose by this package."""


class DocumentError(DocParserError):
    """The input document is missing, unsupported, encrypted or corrupt."""


class ConversionError(DocumentError):
    """An Office document could not be converted to PDF."""


class ModelError(DocParserError):
    """A model endpoint failed or returned output that cannot be used."""
