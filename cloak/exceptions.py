"""Custom exception classes for Cloak CLI."""


class CloakError(Exception):
    """Base exception for all Cloak CLI errors."""


class UnsupportedFormatError(CloakError):
    """Raised when a file has an unsupported format for the selected modality."""


class ModelNotAvailableError(CloakError):
    """Raised when a required model is not downloaded or available."""


class QualityBelowThresholdError(CloakError):
    """Raised when audio quality remains below the minimum threshold after retries."""
