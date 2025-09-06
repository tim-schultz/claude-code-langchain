"""Claude Code LangChain Chat Model Implementation."""

import json
import asyncio
from typing import Any, Dict, List, Optional, Union, Type
import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, BaseMessage
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.outputs import ChatResult, ChatGeneration
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.prompt_values import ChatPromptValue, PromptValue
from pydantic import BaseModel, Field

from .exceptions import (
    ClaudeCodeError, 
    ClaudeSDKNotAvailableError, 
    ClaudeResponseError,
    StructuredOutputError
)

try:
    from claude_code_sdk import ClaudeCodeOptions, ClaudeSDKClient
    CLAUDE_SDK_AVAILABLE = True
except ImportError:
    CLAUDE_SDK_AVAILABLE = False
    ClaudeCodeOptions = None
    ClaudeSDKClient = None

logger = logging.getLogger(__name__)


def _run_async(coro):
    """Run async coroutine, handling both sync and async contexts."""
    try:
        # Try to get the current event loop
        loop = asyncio.get_running_loop()
        # If we're in an async context, run in a thread pool to avoid nested event loops
        import concurrent.futures
        import threading
        
        def run_in_thread():
            return asyncio.run(coro)
        
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(run_in_thread)
            return future.result()
    except RuntimeError:
        # No event loop running, safe to use asyncio.run()
        return asyncio.run(coro)


class ChatClaudeCode(BaseChatModel):
    """LangChain-compatible wrapper for Claude Code using Claude Code SDK.
    
    This class provides a LangChain interface to Claude Code SDK, supporting:
    - Standard chat completions
    - Tool usage capabilities  
    - Structured output generation
    - Async/streaming responses
    """
    
    model: str = Field(default="claude-sonnet-4-20250514", description="Claude model to use")
    max_turns: int = Field(default=40, description="Maximum number of turns")
    max_thinking_tokens: int = Field(default=1000, description="Maximum thinking tokens")
    additional_system_prompt: Optional[str] = Field(default=None, description="Additional system prompt")
    allowed_tools: Optional[List[str]] = Field(default=None, description="Allowed tools for Claude")
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._verify_claude_sdk()
        if self.allowed_tools is None:
            self.allowed_tools = ["Read", "Write", "Bash", "Grep", "WebSearch"]
    
    def _verify_claude_sdk(self) -> None:
        """Verify Claude Code SDK is available."""
        if not CLAUDE_SDK_AVAILABLE:
            raise ClaudeSDKNotAvailableError()
        logger.debug("Claude Code SDK verified")
    
    @property
    def _llm_type(self) -> str:
        return "claude-code"
    
    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Generate response using Claude Code SDK."""
        
        # Convert messages to prompt text
        prompt = self._messages_to_prompt(messages)
        
        # Execute Claude SDK
        response_text = _run_async(self._execute_claude_sdk(prompt, **kwargs))
        
        # Create AIMessage with the result
        message = AIMessage(content=response_text)
        generation = ChatGeneration(message=message)
        
        return ChatResult(generations=[generation])
    
    def invoke(self, input_data: Union[List[BaseMessage], Dict, str, PromptValue], **kwargs) -> AIMessage:
        """Invoke the model with various input types."""
        # Handle different input types
        if isinstance(input_data, (ChatPromptValue, PromptValue)):
            messages = input_data.to_messages()
        elif isinstance(input_data, list):
            messages = input_data
        elif isinstance(input_data, str):
            messages = [HumanMessage(content=input_data)]
        elif isinstance(input_data, dict):
            if "messages" in input_data:
                messages = input_data["messages"]
            else:
                messages = [HumanMessage(content=str(input_data))]
        else:
            raise ValueError(f"Unsupported input type: {type(input_data)}")
        
        # Generate response
        result = self._generate(messages, **kwargs)
        
        # Return the message from the first generation
        if result.generations and result.generations[0].message:
            return result.generations[0].message
        
        # Fallback
        return AIMessage(content="No response generated")
    
    async def _execute_claude_sdk(self, prompt: str, **kwargs) -> str:
        """Execute Claude SDK with the given prompt."""
        
        # Create options for Claude SDK
        options = ClaudeCodeOptions(
            model=self.model,
            system_prompt=None,  # We'll include system messages in the prompt
            append_system_prompt=self.additional_system_prompt,
            max_turns=self.max_turns,
            max_thinking_tokens=self.max_thinking_tokens,
            allowed_tools=self.allowed_tools,
            continue_conversation=False  # Fresh conversation each time
        )
        
        try:
            logger.debug(f"Executing Claude SDK with model: {self.model}")
            
            # Use Claude SDK Client
            async with ClaudeSDKClient(options=options) as client:
                await client.query(prompt)
                
                response_parts = []
                async for message in client.receive_response():
                    if hasattr(message, 'content'):
                        for block in message.content:
                            if hasattr(block, 'text'):
                                response_parts.append(block.text)
                            elif hasattr(block, 'type') and block.type == 'text':
                                response_parts.append(str(block))
                    elif type(message).__name__ == 'ResultMessage':
                        # End of response
                        break
                
                response = '\n'.join(response_parts).strip()
                
                if not response:
                    raise ClaudeResponseError("Empty response from Claude SDK")
                
                return response
                
        except Exception as e:
            if isinstance(e, (ClaudeCodeError, ClaudeResponseError)):
                raise
            raise ClaudeCodeError(f"Unexpected error calling Claude SDK: {e}")
    
    def _messages_to_prompt(self, messages: List[BaseMessage]) -> str:
        """Convert LangChain messages to a prompt string."""
        prompt_parts = []
        
        for message in messages:
            if hasattr(message, 'content'):
                content = message.content
                
                # Handle different message types
                if isinstance(message, SystemMessage):
                    prompt_parts.append(f"System: {content}")
                elif isinstance(message, HumanMessage):
                    prompt_parts.append(f"Human: {content}")
                elif isinstance(message, AIMessage):
                    prompt_parts.append(f"Assistant: {content}")
                else:
                    # Generic message
                    prompt_parts.append(content)
        
        return "\n\n".join(prompt_parts)
    
    def with_structured_output(self, schema: Type[BaseModel], **kwargs) -> "StructuredClaudeCode":
        """Return a version that outputs structured data."""
        return StructuredClaudeCode(
            base_model=self,
            schema=schema,
            **kwargs
        )


class StructuredClaudeCode:
    """Wrapper that converts Claude Code output to structured Pydantic models."""
    
    def __init__(self, base_model: ChatClaudeCode, schema: Type[BaseModel], **kwargs):
        self.base_model = base_model
        self.schema = schema
        self.method = kwargs.get("method", "json_mode")
    
    def invoke(self, input_data: Union[List[BaseMessage], Dict, str, PromptValue]) -> BaseModel:
        """Generate structured output using Claude Code SDK with JSON schema instructions."""
        
        # Handle different input types - convert to messages format
        if isinstance(input_data, (ChatPromptValue, PromptValue)):
            messages = input_data.to_messages()
        elif isinstance(input_data, list):
            messages = input_data
        elif isinstance(input_data, str):
            messages = [HumanMessage(content=input_data)]
        elif isinstance(input_data, dict):
            if "messages" in input_data:
                messages = input_data["messages"]
            else:
                messages = [HumanMessage(content=str(input_data))]
        else:
            raise ValueError(f"Unsupported input type: {type(input_data)}")
        
        # Convert to prompt and add JSON schema instruction
        base_prompt = self.base_model._messages_to_prompt(messages)
        schema_json = json.dumps(self.schema.model_json_schema(), indent=2)
        
        # Create structured output instruction
        structured_prompt = f"""{base_prompt}

IMPORTANT: You must respond with ONLY a valid JSON object that matches this exact schema. No explanations, no markdown, no code blocks - just the JSON.

Required JSON Schema:
{schema_json}

Your response must be valid JSON that starts with {{ and ends with }}."""
        
        # Get response from Claude SDK
        response = _run_async(self.base_model._execute_claude_sdk(structured_prompt))
        
        # Parse JSON response
        try:
            # Try direct JSON parsing
            data = json.loads(response.strip())
        except json.JSONDecodeError:
            # Try to extract JSON from potential markdown or mixed content
            json_content = self._extract_json_from_response(response)
            if json_content:
                data = json.loads(json_content)
            else:
                raise StructuredOutputError(
                    f"Could not parse JSON from Claude Code response. "
                    f"Response was: {response[:500]}..."
                )
        
        # Convert to Pydantic model
        try:
            return self.schema(**data)
        except Exception as e:
            raise StructuredOutputError(
                f"Failed to create {self.schema.__name__} from data {data}: {e}"
            )
    
    def _extract_json_from_response(self, response: str) -> Optional[str]:
        """Try to extract JSON from response text."""
        import re
        
        # Try to find JSON in markdown code blocks
        json_block_match = re.search(r'```json\s*\n(.*?)\n```', response, re.DOTALL)
        if json_block_match:
            return json_block_match.group(1).strip()
        
        # Try to find JSON-like structure
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            return json_match.group().strip()
        
        # Try to find array structure
        array_match = re.search(r'\[.*\]', response, re.DOTALL)
        if array_match:
            return array_match.group().strip()
        
        return None


def get_claude_code_model(
    model_name: str = "claude-sonnet-4-20250514", 
    **kwargs
) -> ChatClaudeCode:
    """Factory function to create Claude Code model instance.
    
    Args:
        model_name: Claude model alias ('sonnet', 'opus') or full name
        **kwargs: Additional model configuration including:
            - max_turns: Maximum number of turns (default: 40)
            - max_thinking_tokens: Maximum thinking tokens (default: 1000)  
            - additional_system_prompt: Additional system prompt
            - allowed_tools: List of allowed tools
        
    Returns:
        ChatClaudeCode instance
        
    Example:
        >>> model = get_claude_code_model(
        ...     model_name="claude-sonnet-4-20250514",
        ...     max_turns=20,
        ...     allowed_tools=["Read", "Write", "WebSearch"]
        ... )
        >>> response = model.invoke("Hello, Claude!")
    """
    return ChatClaudeCode(
        model=model_name,
        max_turns=kwargs.get("max_turns", 40),
        max_thinking_tokens=kwargs.get("max_thinking_tokens", 1000),
        additional_system_prompt=kwargs.get("additional_system_prompt"),
        allowed_tools=kwargs.get("allowed_tools")
    )