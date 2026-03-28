"""Tests for cloak.exceptions — custom exception hierarchy."""

import pytest

from cloak.exceptions import (
    CloakError,
    ModelNotAvailableError,
    QualityBelowThresholdError,
    UnsupportedFormatError,
)


class TestExceptionHierarchy:
    def test_cloak_error_is_exception(self):
        assert issubclass(CloakError, Exception)

    def test_unsupported_format_is_cloak_error(self):
        assert issubclass(UnsupportedFormatError, CloakError)

    def test_model_not_available_is_cloak_error(self):
        assert issubclass(ModelNotAvailableError, CloakError)

    def test_quality_below_threshold_is_cloak_error(self):
        assert issubclass(QualityBelowThresholdError, CloakError)


class TestExceptionMessages:
    def test_unsupported_format_message(self):
        with pytest.raises(UnsupportedFormatError, match="not supported"):
            raise UnsupportedFormatError("Format .xyz is not supported for audio")

    def test_model_not_available_message(self):
        with pytest.raises(ModelNotAvailableError, match="Whisper"):
            raise ModelNotAvailableError("Whisper model not found")

    def test_quality_below_threshold_message(self):
        with pytest.raises(QualityBelowThresholdError, match="PESQ"):
            raise QualityBelowThresholdError("PESQ 2.8 below minimum 3.5 after 3 retries")

    def test_catch_all_subclasses_via_base(self):
        """All custom exceptions should be catchable via CloakError."""
        for exc_cls in (UnsupportedFormatError, ModelNotAvailableError, QualityBelowThresholdError):
            with pytest.raises(CloakError):
                raise exc_cls("test")
