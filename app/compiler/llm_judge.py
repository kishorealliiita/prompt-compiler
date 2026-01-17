"""
LLM-as-Judge - Uses an LLM to evaluate output quality.

This module provides an LLM-based evaluator that scores outputs based on:
- Task completion
- Accuracy
- Completeness
- Clarity
- Usefulness

This complements the deterministic evaluator by assessing quality beyond
just structural correctness.
"""

import json
import os
from typing import Dict, Optional, Tuple

from app.cost_tracker import calculate_cost, extract_token_usage
from app.llm import get_llm, invoke_llm
from app.schemas import EvalCase, TaskSpec


def load_judge_prompt() -> str:
    """Load the judge system prompt."""
    prompt_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "prompts",
        "judge_system.txt",
    )
    with open(prompt_path, "r") as f:
        return f.read()


def create_judge_prompt(
    task_spec: TaskSpec,
    case: EvalCase,
    output: str,
) -> str:
    """
    Create the prompt for the LLM judge.
    
    Args:
        task_spec: The task specification
        case: The evaluation case
        output: The output to evaluate
    
    Returns:
        The formatted prompt for the judge
    """
    # Build task description
    task_desc = f"Task: {task_spec.task_name}\n"
    task_desc += f"Description: {task_spec.description}\n\n"
    
    if task_spec.constraints:
        task_desc += "Constraints:\n"
        for constraint in task_spec.constraints:
            task_desc += f"- {constraint}\n"
        task_desc += "\n"
    
    if task_spec.output_schema:
        task_desc += "Expected Output Schema:\n"
        for field, field_type in task_spec.output_schema.items():
            task_desc += f"- {field}: {field_type}\n"
        task_desc += "\n"
    
    # Build the full prompt
    prompt = f"""Evaluate the following output for the given task.

{task_desc}
Input:
{case.input}

{case.notes if case.notes else ""}

Output to Evaluate:
{output}

Please provide your evaluation in JSON format:
{{
  "score": <float between 0.0 and 1.0>,
  "feedback": "<brief explanation of the score>"
}}
"""
    return prompt


def judge_output(
    task_spec: TaskSpec,
    case: EvalCase,
    output: str,
    model_name: Optional[str] = None,
    temperature: float = 0.0,
) -> Tuple[float, str, Dict[str, int], float]:
    """
    Use an LLM to judge the quality of an output.
    
    Args:
        task_spec: The task specification
        case: The evaluation case
        output: The output to evaluate
        model_name: Optional model name override
        temperature: Temperature for the judge LLM
    
    Returns:
        Tuple of (score, feedback, token_usage, cost)
        - score: Float between 0.0 and 1.0
        - feedback: String feedback from the judge
        - token_usage: Dict with prompt_tokens, completion_tokens, total_tokens
        - cost: Cost in USD
    """
    # Get the judge LLM (use a cheaper model for judging)
    judge_model = model_name or os.getenv("JUDGE_MODEL", "gpt-4o-mini")
    llm = get_llm(model_name=judge_model, temperature=temperature)
    
    # Create prompts
    system_prompt = load_judge_prompt()
    user_prompt = create_judge_prompt(task_spec, case, output)
    
    # Invoke the judge
    response, usage = invoke_llm(
        llm=llm,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        return_usage=True,
    )
    
    # Parse the response
    try:
        # Try to extract JSON from the response
        parsed = json.loads(response)
        score = float(parsed.get("score", 0.0))
        feedback = parsed.get("feedback", "No feedback provided")
        
        # Clamp score to [0.0, 1.0]
        score = max(0.0, min(1.0, score))
        
    except (json.JSONDecodeError, ValueError, KeyError) as e:
        # If parsing fails, try to extract score from text
        import re
        score_match = re.search(r'"score":\s*([0-9.]+)', response)
        if score_match:
            score = float(score_match.group(1))
            score = max(0.0, min(1.0, score))
        else:
            score = 0.5  # Default to middle score if we can't parse
        
        feedback = f"Failed to parse judge response: {str(e)}. Raw response: {response[:200]}"
    
    # Calculate cost
    cost = calculate_cost(
        usage.get("prompt_tokens", 0),
        usage.get("completion_tokens", 0),
        judge_model,
    )
    
    return score, feedback, usage, cost


def judge_result(
    task_spec: TaskSpec,
    case: EvalCase,
    output: str,
    model_name: Optional[str] = None,
) -> Dict:
    """
    Judge a result and return a dict with score and feedback.
    
    This is a convenience wrapper that returns a dict suitable
    for updating EvalResult.
    
    Args:
        task_spec: The task specification
        case: The evaluation case
        output: The output to evaluate
        model_name: Optional model name override
    
    Returns:
        Dict with keys: judge_score, judge_feedback, judge_tokens, judge_cost
    """
    score, feedback, usage, cost = judge_output(
        task_spec=task_spec,
        case=case,
        output=output,
        model_name=model_name,
    )
    
    return {
        "judge_score": score,
        "judge_feedback": feedback,
        "judge_tokens": usage,
        "judge_cost": cost,
    }
