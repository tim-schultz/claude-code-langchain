"""Claude Code LangChain Integration

A LangChain wrapper for Claude Code SDK that provides:
- ChatClaudeCode: LangChain-compatible chat model
- StructuredClaudeCode: Structured output with Pydantic models
- Factory functions for easy model creation
"""

from .chat_model import ChatClaudeCode, StructuredClaudeCode, get_claude_code_model, CLAUDE_SDK_AVAILABLE
from .exceptions import ClaudeCodeError

__version__ = "0.1.0"
__all__ = [
    "ChatClaudeCode",
    "StructuredClaudeCode", 
    "get_claude_code_model",
    "ClaudeCodeError",
    "CLAUDE_SDK_AVAILABLE",
]