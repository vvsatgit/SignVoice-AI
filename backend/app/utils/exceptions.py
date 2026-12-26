"""Domain exceptions mapped to JSON HTTP responses in app.main."""


class NotFoundError(LookupError):
    """Requested resource does not exist."""

    def __init__(self, message: str = "Resource not found.") -> None:
        super().__init__(message)
        self.message = message


class ConflictError(RuntimeError):
    """Request conflicts with the current state."""

    def __init__(self, message: str = "Request conflicts with the current state.") -> None:
        super().__init__(message)
        self.message = message


class TrainingBusyError(ConflictError):
    """A training job is already running."""

    def __init__(self, message: str = "A training job is already running.") -> None:
        super().__init__(message)


__all__ = ["ConflictError", "NotFoundError", "TrainingBusyError"]
