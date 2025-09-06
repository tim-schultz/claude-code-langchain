"""Exceptions for Claude Code LangChain integration."""


class ClaudeCodeError(Exception):
    """Base exception for Claude Code integration issues."""
    pass


class ClaudeSDKNotAvailableError(ClaudeCodeError):
    """Raised when Claude Code SDK is not installed."""
    
    def __init__(self, message: str = None):
        if message is None:
            message = (
                "Claude Code SDK not found. Install with: "
                "pip install claude-code-sdk or uv add claude-code-sdk"
            )
        super().__init__(message)


class ClaudeResponseError(ClaudeCodeError):
    """Raised when Claude SDK returns an invalid or empty response."""
    pass


class StructuredOutputError(ClaudeCodeError):
    """Raised when structured output parsing fails."""
    pass