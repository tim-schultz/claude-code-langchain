"""Tests for exception classes."""

import pytest
from claude_code_langchain.exceptions import (
    ClaudeCodeError,
    ClaudeSDKNotAvailableError,
    ClaudeResponseError,
    StructuredOutputError,
)


class TestExceptions:
    """Test cases for custom exception classes."""

    def test_claude_code_error_base(self):
        """Test base ClaudeCodeError exception."""
        error = ClaudeCodeError("Test error")
        assert str(error) == "Test error"
        assert isinstance(error, Exception)

    def test_claude_sdk_not_available_error_default(self):
        """Test ClaudeSDKNotAvailableError with default message."""
        error = ClaudeSDKNotAvailableError()
        expected_msg = (
            "Claude Code SDK not found. Install with: "
            "pip install claude-code-sdk or uv add claude-code-sdk"
        )
        assert str(error) == expected_msg
        assert isinstance(error, ClaudeCodeError)

    def test_claude_sdk_not_available_error_custom(self):
        """Test ClaudeSDKNotAvailableError with custom message."""
        custom_msg = "Custom SDK not available message"
        error = ClaudeSDKNotAvailableError(custom_msg)
        assert str(error) == custom_msg
        assert isinstance(error, ClaudeCodeError)

    def test_claude_response_error(self):
        """Test ClaudeResponseError."""
        error = ClaudeResponseError("Invalid response")
        assert str(error) == "Invalid response"
        assert isinstance(error, ClaudeCodeError)

    def test_structured_output_error(self):
        """Test StructuredOutputError."""
        error = StructuredOutputError("Parsing failed")
        assert str(error) == "Parsing failed"
        assert isinstance(error, ClaudeCodeError)

    def test_exception_inheritance(self):
        """Test that all custom exceptions inherit from ClaudeCodeError."""
        errors = [
            ClaudeSDKNotAvailableError(),
            ClaudeResponseError("test"),
            StructuredOutputError("test"),
        ]
        
        for error in errors:
            assert isinstance(error, ClaudeCodeError)
            assert isinstance(error, Exception)

    def test_exception_raising(self):
        """Test that exceptions can be properly raised and caught."""
        with pytest.raises(ClaudeSDKNotAvailableError):
            raise ClaudeSDKNotAvailableError()
        
        with pytest.raises(ClaudeResponseError):
            raise ClaudeResponseError("test")
        
        with pytest.raises(StructuredOutputError):
            raise StructuredOutputError("test")
        
        # Test catching base class
        with pytest.raises(ClaudeCodeError):
            raise ClaudeResponseError("test")