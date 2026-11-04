"""Errors mapped to the CLI's documented exit codes."""


class ModelFitError(Exception):
    """An expected user-facing error."""


class ValidationError(ModelFitError):
    """Invalid CLI input or model table."""


class UpdateError(ModelFitError):
    """A table update could not be fetched, verified, or installed."""
