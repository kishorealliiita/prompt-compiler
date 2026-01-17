"""
Cost Tracking - Track token usage and costs for LLM calls.

This module provides utilities to:
1. Extract token usage from LLM responses
2. Calculate costs based on model pricing
3. Track costs across iterations
"""

import os
from typing import Optional

# Model pricing (per 1M tokens) - Update as needed
# Prices are in USD as of 2024
MODEL_PRICING = {
    # OpenAI models
    "gpt-4o": {"input": 2.50, "output": 10.00},  # $2.50/$10.00 per 1M tokens
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},  # $0.15/$0.60 per 1M tokens
    "gpt-4": {"input": 30.00, "output": 60.00},
    "gpt-4-turbo": {"input": 10.00, "output": 30.00},
    "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},
    # Default fallback
    "default": {"input": 0.15, "output": 0.60},  # Use gpt-4o-mini pricing
}


def get_model_pricing(model_name: Optional[str] = None) -> dict:
    """
    Get pricing for a model.
    
    Args:
        model_name: Name of the model
    
    Returns:
        Dict with 'input' and 'output' prices per 1M tokens
    """
    model_name = model_name or os.getenv("LLM_MODEL", "gpt-4o-mini")
    
    # Try exact match first
    if model_name in MODEL_PRICING:
        return MODEL_PRICING[model_name]
    
    # Try partial match (e.g., "gpt-4o-mini-2024-01-01" -> "gpt-4o-mini")
    for key in MODEL_PRICING:
        if key != "default" and model_name.startswith(key):
            return MODEL_PRICING[key]
    
    # Fallback to default
    return MODEL_PRICING["default"]


def extract_token_usage(response) -> dict:
    """
    Extract token usage from LangChain response.
    
    LangChain responses have usage info in response_metadata.
    This function extracts it in a standardized format.
    
    Args:
        response: LangChain response object (AIMessage or similar)
    
    Returns:
        Dict with 'prompt_tokens', 'completion_tokens', 'total_tokens'
        Returns zeros if not available
    """
    usage = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }
    
    # Try to get usage from response_metadata
    if hasattr(response, "response_metadata"):
        metadata = response.response_metadata or {}
        usage_info = metadata.get("token_usage", {})
        
        usage["prompt_tokens"] = usage_info.get("prompt_tokens", 0)
        usage["completion_tokens"] = usage_info.get("completion_tokens", 0)
        usage["total_tokens"] = usage_info.get("total_tokens", 0)
    
    # If total is 0 but we have prompt/completion, calculate
    if usage["total_tokens"] == 0 and (usage["prompt_tokens"] > 0 or usage["completion_tokens"] > 0):
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
    
    return usage


def calculate_cost(
    prompt_tokens: int,
    completion_tokens: int,
    model_name: Optional[str] = None,
) -> float:
    """
    Calculate cost for a LLM call.
    
    Args:
        prompt_tokens: Number of input tokens
        completion_tokens: Number of output tokens
        model_name: Name of the model
    
    Returns:
        Cost in USD
    """
    pricing = get_model_pricing(model_name)
    
    # Convert tokens to millions and multiply by price
    input_cost = (prompt_tokens / 1_000_000) * pricing["input"]
    output_cost = (completion_tokens / 1_000_000) * pricing["output"]
    
    total_cost = input_cost + output_cost
    
    return round(total_cost, 6)  # Round to 6 decimal places


def estimate_tokens(text: str) -> int:
    """
    Estimate token count for text.
    
    This is a rough estimate (4 chars ≈ 1 token for English).
    For accurate counting, use tiktoken library.
    
    Args:
        text: Text to estimate tokens for
    
    Returns:
        Estimated token count
    """
    # Rough estimate: ~4 characters per token for English
    # This is approximate and varies by language/model
    return len(text) // 4


def format_cost(cost: float) -> str:
    """
    Format cost for display.
    
    Args:
        cost: Cost in USD
    
    Returns:
        Formatted string (e.g., "$0.001234" or "$0.00" for very small costs)
    """
    if cost < 0.0001:
        return f"${cost:.6f}"
    elif cost < 0.01:
        return f"${cost:.4f}"
    else:
        return f"${cost:.2f}"
