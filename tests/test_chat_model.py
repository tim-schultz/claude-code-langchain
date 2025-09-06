"""Tests for ChatClaudeCode chat model."""

import pytest
from unittest.mock import Mock, patch, AsyncMock
from pydantic import BaseModel, Field

from claude_code_langchain import ChatClaudeCode, get_claude_code_model
from claude_code_langchain.exceptions import ClaudeSDKNotAvailableError, ClaudeResponseError
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage


class TestChatClaudeCode:
    """Test cases for ChatClaudeCode class."""

    def test_init_default_values(self):
        """Test initialization with default values."""
        model = ChatClaudeCode()
        assert model.model == "claude-sonnet-4-20250514"
        assert model.max_turns == 40
        assert model.max_thinking_tokens == 1000
        assert model.additional_system_prompt is None
        assert model.allowed_tools == ["Read", "Write", "Bash", "Grep", "WebSearch"]

    def test_init_custom_values(self):
        """Test initialization with custom values."""
        model = ChatClaudeCode(
            model="claude-opus-3",
            max_turns=10,
            max_thinking_tokens=500,
            additional_system_prompt="Custom prompt",
            allowed_tools=["Read", "WebSearch"]
        )
        assert model.model == "claude-opus-3"
        assert model.max_turns == 10
        assert model.max_thinking_tokens == 500
        assert model.additional_system_prompt == "Custom prompt"
        assert model.allowed_tools == ["Read", "WebSearch"]

    @patch('claude_code_langchain.chat_model.CLAUDE_SDK_AVAILABLE', False)
    def test_sdk_not_available_error(self):
        """Test error when Claude SDK is not available."""
        with pytest.raises(ClaudeSDKNotAvailableError):
            ChatClaudeCode()

    def test_llm_type(self):
        """Test _llm_type property."""
        model = ChatClaudeCode()
        assert model._llm_type == "claude-code"

    def test_messages_to_prompt(self):
        """Test message conversion to prompt string."""
        model = ChatClaudeCode()
        messages = [
            SystemMessage(content="You are helpful."),
            HumanMessage(content="Hello"),
            AIMessage(content="Hi there!")
        ]
        
        prompt = model._messages_to_prompt(messages)
        expected = "System: You are helpful.\n\nHuman: Hello\n\nAssistant: Hi there!"
        assert prompt == expected

    def test_messages_to_prompt_generic_message(self):
        """Test message conversion with generic message."""
        model = ChatClaudeCode()
        # Create a mock message that's not System/Human/AI
        generic_msg = Mock()
        generic_msg.content = "Generic content"
        
        messages = [generic_msg]
        prompt = model._messages_to_prompt(messages)
        assert prompt == "Generic content"

    @patch('claude_code_langchain.chat_model.asyncio.run')
    def test_invoke_string_input(self, mock_run):
        """Test invoke with string input."""
        mock_run.return_value = "Mocked response"
        model = ChatClaudeCode()
        
        response = model.invoke("Hello")
        assert isinstance(response, AIMessage)
        assert response.content == "Mocked response"

    @patch('claude_code_langchain.chat_model.asyncio.run')
    def test_invoke_messages_input(self, mock_run):
        """Test invoke with messages input."""
        mock_run.return_value = "Mocked response"
        model = ChatClaudeCode()
        
        messages = [HumanMessage(content="Hello")]
        response = model.invoke(messages)
        assert isinstance(response, AIMessage)
        assert response.content == "Mocked response"

    @patch('claude_code_langchain.chat_model.asyncio.run')
    def test_invoke_dict_input(self, mock_run):
        """Test invoke with dictionary input."""
        mock_run.return_value = "Mocked response"
        model = ChatClaudeCode()
        
        # Dict with messages
        response = model.invoke({"messages": [HumanMessage(content="Hello")]})
        assert isinstance(response, AIMessage)
        
        # Dict without messages
        response = model.invoke({"text": "Hello"})
        assert isinstance(response, AIMessage)

    def test_invoke_unsupported_input(self):
        """Test invoke with unsupported input type."""
        model = ChatClaudeCode()
        
        with pytest.raises(ValueError, match="Unsupported input type"):
            model.invoke(123)  # Unsupported type

    @patch('claude_code_langchain.chat_model.ClaudeSDKClient')
    async def test_execute_claude_sdk_success(self, mock_client_class):
        """Test successful Claude SDK execution."""
        # Mock the client and its methods
        mock_client = AsyncMock()
        mock_client_class.return_value.__aenter__.return_value = mock_client
        
        # Mock response message with content
        mock_block = Mock()
        mock_block.text = "Test response"
        
        mock_message = Mock()
        mock_message.content = [mock_block]
        
        mock_client.receive_response.return_value.__aiter__ = AsyncMock(
            return_value=iter([mock_message])
        )
        
        model = ChatClaudeCode()
        result = await model._execute_claude_sdk("Test prompt")
        assert result == "Test response"

    @patch('claude_code_langchain.chat_model.ClaudeSDKClient')
    async def test_execute_claude_sdk_empty_response(self, mock_client_class):
        """Test Claude SDK execution with empty response."""
        mock_client = AsyncMock()
        mock_client_class.return_value.__aenter__.return_value = mock_client
        mock_client.receive_response.return_value.__aiter__ = AsyncMock(
            return_value=iter([])
        )
        
        model = ChatClaudeCode()
        with pytest.raises(ClaudeResponseError, match="Empty response from Claude SDK"):
            await model._execute_claude_sdk("Test prompt")

    def test_with_structured_output(self):
        """Test with_structured_output method."""
        class TestSchema(BaseModel):
            name: str = Field(description="A name")
        
        model = ChatClaudeCode()
        structured = model.with_structured_output(TestSchema)
        
        # Import here to avoid circular import issues in tests
        from claude_code_langchain.chat_model import StructuredClaudeCode
        assert isinstance(structured, StructuredClaudeCode)
        assert structured.schema == TestSchema


class TestFactoryFunction:
    """Test cases for get_claude_code_model factory function."""

    def test_get_claude_code_model_defaults(self):
        """Test factory function with default values."""
        model = get_claude_code_model()
        assert isinstance(model, ChatClaudeCode)
        assert model.model == "claude-sonnet-4-20250514"
        assert model.max_turns == 40
        assert model.max_thinking_tokens == 1000

    def test_get_claude_code_model_custom(self):
        """Test factory function with custom values."""
        model = get_claude_code_model(
            model_name="claude-opus-3",
            max_turns=5,
            max_thinking_tokens=100,
            additional_system_prompt="Test prompt",
            allowed_tools=["Read"]
        )
        assert isinstance(model, ChatClaudeCode)
        assert model.model == "claude-opus-3"
        assert model.max_turns == 5
        assert model.max_thinking_tokens == 100
        assert model.additional_system_prompt == "Test prompt"
        assert model.allowed_tools == ["Read"]