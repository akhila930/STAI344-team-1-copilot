"""Shared application error types so callers (UI, CLI, tests) can handle failures consistently."""


class AppError(Exception):
    """Base class for all expected application errors."""


class ModelConnectionError(AppError):
    """Ollama server is unreachable (not running, wrong URL)."""


class ModelTimeoutError(AppError):
    """Ollama did not respond within the configured timeout."""



class ModelResponseError(AppError):
    """Ollama returned a non-200 status or a malformed body (e.g. model not pulled)."""


class RateLimitError(AppError):
    """Local rolling-window rate limit exceeded."""

    def __init__(self, retry_after_s: float):
        self.retry_after_s = retry_after_s
        super().__init__(f"Rate limit reached. Try again in {retry_after_s:.0f}s.")


class IngestionError(AppError):
    """A source document could not be loaded."""


class IndexError_(AppError):
    """The vector index is missing, corrupt, or built with a different embedding model."""


class FeedbackError(AppError):
    """Answer feedback was invalid or could not be saved/read."""