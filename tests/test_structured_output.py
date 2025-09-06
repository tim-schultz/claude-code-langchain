"""Tests for StructuredClaudeCode."""

import json
import pytest
from unittest.mock import Mock, patch, AsyncMock
from pydantic import BaseModel, Field

from claude_code_langchain import ChatClaudeCode
from claude_code_langchain.chat_model import StructuredClaudeCode
from claude_code_langchain.exceptions import StructuredOutputError
from langchain_core.messages import HumanMessage


class TestSchema(BaseModel):
    """Test schema for structured output tests."""
    name: str = Field(description="A person's name")
    age: int = Field(description="A person's age")
    city: str = Field(description="City of residence")


class TestStructuredClaudeCode:
    """Test cases for StructuredClaudeCode class."""

    def test_init(self):
        """Test initialization of StructuredClaudeCode."""
        base_model = ChatClaudeCode()
        structured = StructuredClaudeCode(base_model, TestSchema)
        
        assert structured.base_model == base_model
        assert structured.schema == TestSchema
        assert structured.method == "json_mode"

    def test_init_custom_method(self):
        """Test initialization with custom method."""
        base_model = ChatClaudeCode()
        structured = StructuredClaudeCode(base_model, TestSchema, method="custom")
        
        assert structured.method == "custom"

    @patch('claude_code_langchain.chat_model.asyncio.run')
    def test_invoke_valid_json_response(self, mock_run):
        """Test invoke with valid JSON response."""
        # Mock response with valid JSON
        valid_json = {
            "name": "John Doe",
            "age": 30,
            "city": "New York"
        }
        mock_run.return_value = json.dumps(valid_json)
        
        base_model = ChatClaudeCode()
        structured = StructuredClaudeCode(base_model, TestSchema)
        
        result = structured.invoke("Create a person")
        assert isinstance(result, TestSchema)
        assert result.name == "John Doe"
        assert result.age == 30
        assert result.city == "New York"

    @patch('claude_code_langchain.chat_model.asyncio.run')
    def test_invoke_json_in_markdown(self, mock_run):
        """Test invoke with JSON wrapped in markdown."""
        valid_json = {
            "name": "Jane Smith",
            "age": 25,
            "city": "Boston"
        }
        markdown_response = f"""Here's the structured data:

```json
{json.dumps(valid_json, indent=2)}
```

Hope this helps!"""
        
        mock_run.return_value = markdown_response
        
        base_model = ChatClaudeCode()
        structured = StructuredClaudeCode(base_model, TestSchema)
        
        result = structured.invoke("Create a person")
        assert isinstance(result, TestSchema)
        assert result.name == "Jane Smith"
        assert result.age == 25
        assert result.city == "Boston"

    @patch('claude_code_langchain.chat_model.asyncio.run')
    def test_invoke_json_extraction(self, mock_run):
        """Test JSON extraction from mixed content."""
        valid_json = {
            "name": "Bob Wilson",
            "age": 35,
            "city": "Chicago"
        }
        mixed_response = f"""
        Here's some text before the JSON.
        
        {json.dumps(valid_json)}
        
        And some text after.
        """
        
        mock_run.return_value = mixed_response
        
        base_model = ChatClaudeCode()
        structured = StructuredClaudeCode(base_model, TestSchema)
        
        result = structured.invoke("Create a person")
        assert isinstance(result, TestSchema)
        assert result.name == "Bob Wilson"

    @patch('claude_code_langchain.chat_model.asyncio.run')
    def test_invoke_invalid_json(self, mock_run):
        """Test invoke with invalid JSON response."""
        mock_run.return_value = "This is not JSON at all!"
        
        base_model = ChatClaudeCode()
        structured = StructuredClaudeCode(base_model, TestSchema)
        
        with pytest.raises(StructuredOutputError, match="Could not parse JSON"):
            structured.invoke("Create a person")

    @patch('claude_code_langchain.chat_model.asyncio.run')
    def test_invoke_invalid_schema(self, mock_run):
        """Test invoke with JSON that doesn't match schema."""
        # JSON missing required fields
        invalid_json = {"name": "John"}  # Missing age and city
        mock_run.return_value = json.dumps(invalid_json)
        
        base_model = ChatClaudeCode()
        structured = StructuredClaudeCode(base_model, TestSchema)
        
        with pytest.raises(StructuredOutputError, match="Failed to create TestSchema"):
            structured.invoke("Create a person")

    def test_invoke_string_input(self):
        """Test invoke with string input."""
        base_model = ChatClaudeCode()
        structured = StructuredClaudeCode(base_model, TestSchema)
        
        with patch('claude_code_langchain.chat_model.asyncio.run') as mock_run:
            mock_run.return_value = '{"name": "Test", "age": 25, "city": "Test City"}'
            result = structured.invoke("Create a person")
            assert isinstance(result, TestSchema)

    def test_invoke_messages_input(self):
        """Test invoke with messages input."""
        base_model = ChatClaudeCode()
        structured = StructuredClaudeCode(base_model, TestSchema)
        
        messages = [HumanMessage(content="Create a person")]
        
        with patch('claude_code_langchain.chat_model.asyncio.run') as mock_run:
            mock_run.return_value = '{"name": "Test", "age": 25, "city": "Test City"}'
            result = structured.invoke(messages)
            assert isinstance(result, TestSchema)

    def test_invoke_dict_input(self):
        """Test invoke with dictionary input."""
        base_model = ChatClaudeCode()
        structured = StructuredClaudeCode(base_model, TestSchema)
        
        with patch('claude_code_langchain.chat_model.asyncio.run') as mock_run:
            mock_run.return_value = '{"name": "Test", "age": 25, "city": "Test City"}'
            
            # Dict with messages
            result = structured.invoke({"messages": [HumanMessage(content="Test")]})
            assert isinstance(result, TestSchema)
            
            # Dict without messages
            result = structured.invoke({"content": "Test"})
            assert isinstance(result, TestSchema)

    def test_invoke_unsupported_input(self):
        """Test invoke with unsupported input type."""
        base_model = ChatClaudeCode()
        structured = StructuredClaudeCode(base_model, TestSchema)
        
        with pytest.raises(ValueError, match="Unsupported input type"):
            structured.invoke(123)

    def test_extract_json_from_response_markdown(self):
        """Test JSON extraction from markdown code block."""
        base_model = ChatClaudeCode()
        structured = StructuredClaudeCode(base_model, TestSchema)
        
        response = """```json
{
  "name": "Test",
  "age": 30,
  "city": "Test City"
}
```"""
        
        extracted = structured._extract_json_from_response(response)
        assert extracted is not None
        parsed = json.loads(extracted)
        assert parsed["name"] == "Test"

    def test_extract_json_from_response_object(self):
        """Test JSON extraction from object in text."""
        base_model = ChatClaudeCode()
        structured = StructuredClaudeCode(base_model, TestSchema)
        
        response = 'Some text {"name": "Test", "age": 30, "city": "Test City"} more text'
        
        extracted = structured._extract_json_from_response(response)
        assert extracted is not None
        parsed = json.loads(extracted)
        assert parsed["name"] == "Test"

    def test_extract_json_from_response_array(self):
        """Test JSON extraction from array in text."""
        base_model = ChatClaudeCode()
        structured = StructuredClaudeCode(base_model, TestSchema)
        
        response = 'Some text [{"name": "Test", "age": 30}] more text'
        
        extracted = structured._extract_json_from_response(response)
        assert extracted is not None
        assert extracted == '[{"name": "Test", "age": 30}]'

    def test_extract_json_from_response_none(self):
        """Test JSON extraction when no JSON found."""
        base_model = ChatClaudeCode()
        structured = StructuredClaudeCode(base_model, TestSchema)
        
        response = "This response contains no JSON at all!"
        
        extracted = structured._extract_json_from_response(response)
        assert extracted is None