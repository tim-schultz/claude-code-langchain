# Claude Code LangChain

A LangChain integration for Claude Code SDK that provides chat models and structured output capabilities.

## Features

- 🤖 **LangChain-compatible chat model** for Claude Code SDK
- 🔧 **Structured output** with Pydantic model validation
- ⚡ **Async support** for streaming responses
- 🛠️ **Tool usage capabilities** (Read, Write, Bash, WebSearch, etc.)
- 📝 **Type hints** and comprehensive error handling

## Installation

```bash
# Using uv (recommended)
uv add claude-code-langchain

# Using pip
pip install claude-code-langchain

# For development
uv add claude-code-langchain --dev
```

### Prerequisites

This package requires the Claude Code SDK to be installed:

```bash
# Install Claude Code SDK
pip install claude-code-sdk

# Install Claude Code CLI (requires Node.js 18+)
npm install -g @anthropic-ai/claude-code
```

## Quick Start

### Basic Chat Model

```python
from claude_code_langchain import ChatClaudeCode

# Create a chat model
model = ChatClaudeCode(
    model="claude-sonnet-4-20250514",
    max_turns=20,
    allowed_tools=["Read", "Write", "WebSearch"]
)

# Simple chat
response = model.invoke("Hello, how are you?")
print(response.content)

# Chat with messages
from langchain_core.messages import HumanMessage, SystemMessage

messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="What is the capital of France?")
]
response = model.invoke(messages)
print(response.content)
```

### Structured Output

```python
from claude_code_langchain import get_claude_code_model
from pydantic import BaseModel

class PersonInfo(BaseModel):
    name: str
    age: int
    occupation: str

# Create structured output model
model = get_claude_code_model()
structured_model = model.with_structured_output(PersonInfo)

# Get structured response
person = structured_model.invoke("Tell me about a fictional software engineer named Alice who is 28.")
print(f"Name: {person.name}, Age: {person.age}, Job: {person.occupation}")
```

### Factory Function

```python
from claude_code_langchain import get_claude_code_model

# Quick model creation with custom settings
model = get_claude_code_model(
    model_name="claude-sonnet-4-20250514",
    max_turns=10,
    max_thinking_tokens=2000,
    allowed_tools=["WebSearch", "Read"],
    additional_system_prompt="You are an expert Python developer."
)

response = model.invoke("Write a simple Python function to calculate factorial.")
```

## API Reference

### ChatClaudeCode

The main chat model class that implements LangChain's `BaseChatModel` interface.

**Parameters:**
- `model` (str): Claude model to use (default: "claude-sonnet-4-20250514")
- `max_turns` (int): Maximum number of conversation turns (default: 40)
- `max_thinking_tokens` (int): Maximum thinking tokens (default: 1000)
- `additional_system_prompt` (str, optional): Additional system prompt
- `allowed_tools` (List[str], optional): Allowed tools for Claude

**Methods:**
- `invoke(input_data)`: Generate a response
- `with_structured_output(schema)`: Create structured output version

### StructuredClaudeCode

Wrapper for generating structured output using Pydantic models.

**Methods:**
- `invoke(input_data)`: Generate structured response matching the schema

### Factory Functions

- `get_claude_code_model(**kwargs)`: Create a `ChatClaudeCode` instance with custom settings

## Error Handling

The package provides specific exception types:

```python
from claude_code_langchain import ClaudeCodeError

try:
    model = ChatClaudeCode()
    response = model.invoke("Hello")
except ClaudeCodeError as e:
    print(f"Claude Code error: {e}")
```

**Exception Types:**
- `ClaudeCodeError`: Base exception
- `ClaudeSDKNotAvailableError`: Claude Code SDK not installed
- `ClaudeResponseError`: Invalid/empty response from Claude
- `StructuredOutputError`: Structured output parsing failed

## Integration with LangChain

This package is fully compatible with LangChain components:

```python
from langchain.chains import LLMChain
from langchain.prompts import ChatPromptTemplate
from claude_code_langchain import ChatClaudeCode

# Create a chain
model = ChatClaudeCode()
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("human", "{question}")
])

chain = LLMChain(llm=model, prompt=prompt)
result = chain.run(question="What is machine learning?")
```

## Development

### Setup

```bash
# Clone the repository
git clone https://github.com/timschultz/claude-code-langchain.git
cd claude-code-langchain

# Install dependencies
uv sync --dev

# Run tests
pytest

# Code formatting
black src/ tests/
isort src/ tests/

# Type checking
mypy src/
```

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=claude_code_langchain

# Run specific test file
pytest tests/test_chat_model.py
```

## Requirements

- Python >= 3.9
- `langchain-core >= 0.3.0`
- `claude-code-sdk >= 0.0.20`
- `pydantic >= 2.0.0`

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Add tests for your changes
5. Run the test suite (`pytest`)
6. Commit your changes (`git commit -m 'Add amazing feature'`)
7. Push to the branch (`git push origin feature/amazing-feature`)
8. Open a Pull Request

## Changelog

### 0.1.0
- Initial release
- Basic chat model implementation
- Structured output support
- Factory functions
- Comprehensive error handling