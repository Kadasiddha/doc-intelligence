class PdfPasswordRequiredError(Exception):
    """Raised when a PDF is encrypted and no/incorrect password was supplied."""


class UnsupportedFileTypeError(Exception):
    """Raised when uploaded bytes don't match a supported magic-byte signature."""


class AlreadyInProgressError(Exception):
    """Raised when a background pipeline step is already running for a document."""


class InvalidPipelineStateError(Exception):
    """Raised when a pipeline step is requested out of order (e.g. table extraction
    before markdown extraction has completed)."""
