"""
Prompt Runner - Executes a prompt against eval cases.

This component takes a prompt and runs it against all eval cases,
collecting the outputs for evaluation.

Supports both regular and streaming execution for better UX.
"""

import os

from app.cost_tracker import calculate_cost, extract_token_usage, estimate_tokens
from app.llm import get_llm, invoke_llm, invoke_llm_streaming
from app.schemas import EvalCase, EvalResult

try:
    from rich.console import Console
    from rich.live import Live
    from rich.panel import Panel
    from rich.text import Text
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False
    Console = None


def run_prompt_on_case(
    prompt: str,
    case: EvalCase,
    stream: bool = False,
    show_progress: bool = True,
) -> EvalResult:
    """
    Run a prompt against a single eval case.
    
    This is where we actually execute the prompt we're testing.
    We give the LLM the prompt + the case input, and get back an output.
    
    Args:
        prompt: The prompt text to test
        case: The eval case (input to test with)
        stream: If True, stream the response and show progress
        show_progress: If True and stream=True, display streaming progress
    
    Returns:
        EvalResult with the output and initial metadata
    """
    llm = get_llm(temperature=0.0)  # Deterministic for testing
    
    # Replace placeholder with actual incident logs
    # Support multiple placeholder formats for flexibility
    # NOTE: We use .replace() instead of .format() to avoid conflicts with JSON braces in examples
    if "[INSERT INCIDENT LOGS HERE]" in prompt:
        full_prompt = prompt.replace("[INSERT INCIDENT LOGS HERE]", case.input)
    elif "[INSERT INCIDENT LOG HERE]" in prompt:
        full_prompt = prompt.replace("[INSERT INCIDENT LOG HERE]", case.input)
    elif "{INCIDENT_LOGS}" in prompt:
        full_prompt = prompt.replace("{INCIDENT_LOGS}", case.input)
    elif "{incident_logs}" in prompt:
        # Use replace instead of format to avoid KeyError with JSON braces in prompt examples
        full_prompt = prompt.replace("{incident_logs}", case.input)
    else:
        # Fallback: append at the end with clear section header
        full_prompt = f"{prompt}\n\n## Incident Logs\n\n{case.input}"
    
    try:
        # Get model name for cost calculation
        model_name = os.getenv("LLM_MODEL", "gpt-4o-mini")
        
        if stream:
            # Use streaming for better UX
            # Note: Streaming doesn't provide usage info easily, so we estimate
            output = _run_with_streaming(
                llm=llm,
                system_prompt="You are a helpful assistant that follows instructions precisely.",
                user_prompt=full_prompt,
                case_id=case.id,
                show_progress=show_progress,
            )
            # Estimate tokens for streaming (rough estimate)
            estimated_tokens = estimate_tokens(full_prompt + output)
            tokens_used = {
                "prompt_tokens": estimate_tokens(full_prompt),
                "completion_tokens": estimate_tokens(output),
                "total_tokens": estimated_tokens,
            }
            cost = calculate_cost(
                tokens_used["prompt_tokens"],
                tokens_used["completion_tokens"],
                model_name,
            )
        else:
            # Regular non-streaming invocation with usage tracking
            output, usage = invoke_llm(
                llm=llm,
                system_prompt="You are a helpful assistant that follows instructions precisely.",
                user_prompt=full_prompt,
                return_usage=True,
            )
            tokens_used = usage
            cost = calculate_cost(
                tokens_used.get("prompt_tokens", 0),
                tokens_used.get("completion_tokens", 0),
                model_name,
            )
        
        return EvalResult(
            case_id=case.id,
            input=case.input,
            output=output,
            raw_output=output,
            tokens_used=tokens_used,
            cost=cost,
        )
    except Exception as e:
        # If the LLM call fails, record the error
        return EvalResult(
            case_id=case.id,
            input=case.input,
            errors=[f"LLM invocation failed: {str(e)}"],
        )


def _run_with_streaming(
    llm,
    system_prompt: str,
    user_prompt: str,
    case_id: str,
    show_progress: bool = True,
) -> str:
    """
    Run LLM with streaming and show progress.
    
    This demonstrates streaming in LangChain - tokens appear as they're generated.
    
    Args:
        llm: The ChatModel instance
        system_prompt: System-level instructions
        user_prompt: The actual prompt/question
        case_id: Case identifier for display
        show_progress: Whether to show streaming progress
    
    Returns:
        Complete response as string
    """
    full_response = ""
    
    if show_progress and RICH_AVAILABLE:
        # Use Rich for nice progress display
        console = Console()
        console.print(f"[dim]Streaming response for {case_id}...[/dim]")
        
        # Create a text object that we'll update
        response_text = Text()
        response_text.append("Response: ", style="cyan")
        
        with Live(response_text, console=console, refresh_per_second=10) as live:
            # Stream chunks and accumulate
            for chunk in invoke_llm_streaming(llm, system_prompt, user_prompt):
                full_response += chunk
                # Update display (show last 100 chars to avoid clutter)
                display_text = chunk if len(chunk) < 100 else chunk[-100:]
                response_text.append(display_text, style="green")
        
        console.print(f"[green]✓[/green] [dim]Completed {case_id} ({len(full_response)} chars)[/dim]\n")
    else:
        # Simple streaming without Rich
        print(f"Streaming response for {case_id}...", end="", flush=True)
        for chunk in invoke_llm_streaming(llm, system_prompt, user_prompt):
            full_response += chunk
            print(".", end="", flush=True)
        print(" ✓\n")
    
    return full_response


def run_prompt_on_cases(
    prompt: str,
    cases: list[EvalCase],
    stream: bool = False,
    show_progress: bool = True,
) -> list[EvalResult]:
    """
    Run a prompt against all eval cases.
    
    Args:
        prompt: The prompt text to test
        cases: List of eval cases
        stream: If True, stream responses and show progress
        show_progress: If True and stream=True, display streaming progress
    
    Returns:
        List of EvalResult objects, one per case
    """
    results = []
    total = len(cases)
    
    if stream and RICH_AVAILABLE and show_progress:
        console = Console()
        console.print(f"[cyan]Running prompt on {total} cases with streaming...[/cyan]\n")
    
    for idx, case in enumerate(cases, 1):
        if stream and RICH_AVAILABLE and show_progress:
            console.print(f"[dim][{idx}/{total}][/dim] ", end="")
        
        result = run_prompt_on_case(
            prompt,
            case,
            stream=stream,
            show_progress=show_progress,
        )
        results.append(result)
    
    return results
