#!/usr/bin/env python3
"""Basic usage examples for claude-code-langchain."""

import asyncio
from claude_code_langchain import ChatClaudeCode, get_claude_code_model
from langchain_core.messages import HumanMessage, SystemMessage


def basic_chat_example():
    """Basic chat example."""
    print("=== Basic Chat Example ===")
    
    # Create a chat model
    model = ChatClaudeCode(
        model="claude-sonnet-4-20250514",
        max_turns=10,
        allowed_tools=["WebSearch", "Read"]
    )
    
    # Simple string input
    response = model.invoke("Hello! Can you tell me a joke?")
    print(f"Response: {response.content}")
    print()


def messages_example():
    """Example using LangChain message objects."""
    print("=== Messages Example ===")
    
    model = get_claude_code_model(max_turns=5)
    
    messages = [
        SystemMessage(content="You are a helpful Python programming assistant."),
        HumanMessage(content="Write a simple function to calculate the factorial of a number.")
    ]
    
    response = model.invoke(messages)
    print(f"Response: {response.content}")
    print()


def factory_function_example():
    """Example using the factory function."""
    print("=== Factory Function Example ===")
    
    # Use factory function for easy setup
    model = get_claude_code_model(
        model_name="claude-sonnet-4-20250514",
        max_turns=15,
        max_thinking_tokens=2000,
        allowed_tools=["WebSearch", "Read", "Write"],
        additional_system_prompt="You are an expert software engineer."
    )
    
    response = model.invoke("What are the key principles of clean code?")
    print(f"Response: {response.content}")
    print()


def error_handling_example():
    """Example of error handling."""
    print("=== Error Handling Example ===")
    
    try:
        # This might fail if Claude SDK isn't available
        model = ChatClaudeCode()
        response = model.invoke("Hello")
        print(f"Success: {response.content}")
    except Exception as e:
        print(f"Error occurred: {e}")
    print()


if __name__ == "__main__":
    print("Claude Code LangChain - Basic Usage Examples\n")
    
    # Run examples
    try:
        basic_chat_example()
        messages_example()
        factory_function_example()
        error_handling_example()
    except Exception as e:
        print(f"Example failed: {e}")
        print("Make sure you have claude-code-sdk installed and properly configured.")