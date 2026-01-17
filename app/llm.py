"""
LLM client wrapper using LangChain.

LangChain provides a unified interface for different LLM providers.
This module wraps LangChain's ChatModel to make it easy to swap providers.

Key LangChain concepts:
- ChatModel: The base interface for LLM providers
- ChatPromptTemplate: Templates for constructing prompts
- Messages: System, Human, and Assistant messages
"""

import os
from typing import Optional

from langchain_openai import ChatOpenAI
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage


def get_llm(model_name: Optional[str] = None, temperature: float = 0.0) -> BaseChatModel:
    """
    Create a LangChain ChatModel instance.
    
    This function abstracts away the provider-specific setup.
    Currently supports OpenAI, but you can easily add others:
    - Anthropic: from langchain_anthropic import ChatAnthropic
    - Google: from langchain_google_genai import ChatGoogleGenerativeAI
    - Local: from langchain_ollama import ChatOllama
    
    Args:
        model_name: Name of the model to use (defaults to env var or gpt-4o-mini)
        temperature: Sampling temperature (0.0 = deterministic, higher = creative)
    
    Returns:
        A ChatModel instance ready to use
    """
    model_name = model_name or os.getenv("LLM_MODEL", "gpt-4o-mini")
    api_key = os.getenv("OPENAI_API_KEY")
    
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY environment variable not set. "
            "Please set it to your OpenAI API key."
        )
    
    # Create the ChatModel
    # LangChain's ChatOpenAI handles all the API communication
    llm = ChatOpenAI(
        model_name=model_name,
        temperature=temperature,
        api_key=api_key,
    )
    
    return llm


def invoke_llm(
    llm: BaseChatModel,
    system_prompt: str,
    user_prompt: str,
    temperature: Optional[float] = None,
    return_usage: bool = False,
) -> str | tuple[str, dict]:
    """
    Invoke the LLM with a system and user message.
    
    LangChain uses a message-based interface:
    - SystemMessage: Instructions for the model's behavior
    - HumanMessage: The user's input
    - AIMessage: The model's response (returned automatically)
    
    Args:
        llm: The ChatModel instance
        system_prompt: System-level instructions
        user_prompt: The actual prompt/question
        temperature: Override default temperature for this call
    
    Returns:
        The model's response as a string
    """
    # Create messages
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    
    # If temperature override is provided, we'd need to create a new instance
    # For simplicity, we'll use the default temperature from the llm
    if temperature is not None:
        # Note: In production, you might want to handle this differently
        # by creating a new llm instance with the desired temperature
        pass
    
    # Invoke the model
    # The invoke method returns an AIMessage, we extract the content
    response = llm.invoke(messages)
    
    if return_usage:
        # Extract usage information from response
        usage = {}
        if hasattr(response, "response_metadata"):
            metadata = response.response_metadata or {}
            usage_info = metadata.get("token_usage", {})
            usage = {
                "prompt_tokens": usage_info.get("prompt_tokens", 0),
                "completion_tokens": usage_info.get("completion_tokens", 0),
                "total_tokens": usage_info.get("total_tokens", 0),
            }
            # Calculate total if not provided
            if usage["total_tokens"] == 0 and (usage["prompt_tokens"] > 0 or usage["completion_tokens"] > 0):
                usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        
        return response.content, usage
    
    return response.content


def invoke_llm_streaming(
    llm: BaseChatModel,
    system_prompt: str,
    user_prompt: str,
):
    """
    Invoke the LLM with streaming output.
    
    Streaming allows you to see tokens as they're generated,
    which is useful for long responses or better UX.
    
    Args:
        llm: The ChatModel instance
        system_prompt: System-level instructions
        user_prompt: The actual prompt/question
    
    Yields:
        Chunks of the response as they're generated
    """
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    
    # stream() returns an async iterator
    # For sync usage, we can use invoke with stream=True
    for chunk in llm.stream(messages):
        if chunk.content:
            yield chunk.content
