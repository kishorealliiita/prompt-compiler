"""
Evaluator - Scores outputs deterministically and optionally with LLM-as-judge.

This component checks if outputs meet the requirements:
- Valid JSON
- Required fields present
- Correct types
- Constraints satisfied

Optionally uses LLM-as-judge for quality assessment beyond structure.
"""

import json
import os
import re
from typing import Any, Dict, Optional

from app.schemas import EvalCase, EvalResult, TaskSpec


def extract_json_from_text(text: str) -> tuple[Dict[str, Any] | None, str | None]:
    """
    Extract JSON from text, handling markdown code fences.
    
    Many LLMs wrap JSON in ```json ... ``` blocks.
    We need to extract just the JSON part.
    
    Returns:
        Tuple of (parsed_json_dict, error_message)
    """
    # Try to parse directly first
    try:
        return json.loads(text), None
    except json.JSONDecodeError:
        pass
    
    # Try to extract from markdown code blocks
    # Pattern: ```json ... ``` or ``` ... ```
    json_pattern = r"```(?:json)?\s*(\{.*?\})\s*```"
    match = re.search(json_pattern, text, re.DOTALL)
    
    if match:
        try:
            return json.loads(match.group(1)), None
        except json.JSONDecodeError as e:
            return None, f"JSON in code block is invalid: {str(e)}"
    
    # Try to find JSON object in the text
    # Look for { ... } pattern
    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group(0)), None
        except json.JSONDecodeError as e:
            return None, f"Found JSON-like structure but invalid: {str(e)}"
    
    return None, "No valid JSON found in output"


def check_field_exists(data: Dict[str, Any], field: str) -> bool:
    """Check if a field exists in the data."""
    return field in data


def check_field_type(data: Dict[str, Any], field: str, expected_type: str) -> bool:
    """
    Check if a field has the expected type.
    
    Supports: string, float, int, array, boolean
    """
    if field not in data:
        return False
    
    value = data[field]
    
    type_map = {
        "string": str,
        "float": (float, int),  # Accept int as float
        "int": int,
        "boolean": bool,
        "array": list,
    }
    
    expected_python_type = type_map.get(expected_type.lower())
    if expected_python_type is None:
        return True  # Unknown type, skip check
    
    if isinstance(expected_python_type, tuple):
        return isinstance(value, expected_python_type)
    return isinstance(value, expected_python_type)


def check_constraints(data: Dict[str, Any], task_spec: TaskSpec) -> tuple[bool, list[str]]:
    """
    Check if output satisfies task constraints.
    
    Currently handles:
    - confidence in [0, 1] range
    - next_actions has at least 1 item
    
    Returns:
        Tuple of (all_passed, list_of_errors)
    """
    errors = []
    
    # Check confidence range if field exists
    if "confidence" in data:
        conf = data["confidence"]
        if isinstance(conf, (int, float)):
            if not (0.0 <= conf <= 1.0):
                errors.append(f"confidence must be between 0 and 1, got {conf}")
        else:
            errors.append(f"confidence must be a number, got {type(conf).__name__}")
    
    # Check next_actions has items
    if "next_actions" in data:
        if not isinstance(data["next_actions"], list):
            errors.append("next_actions must be an array")
        elif len(data["next_actions"]) == 0:
            errors.append("next_actions must have at least 1 item")
    
    return len(errors) == 0, errors


def evaluate_result(
    result: EvalResult,
    task_spec: TaskSpec,
    case: Optional[EvalCase] = None,
    use_llm_judge: bool = False,
) -> EvalResult:
    """
    Evaluate a single result against the task spec.
    
    This performs all the deterministic checks:
    1. JSON validity
    2. Required fields
    3. Type checking
    4. Constraint satisfaction
    
    Optionally uses LLM-as-judge for quality assessment.
    
    Args:
        result: The EvalResult to evaluate (should have output set)
        task_spec: The task specification with requirements
        case: The EvalCase (needed for LLM judge)
        use_llm_judge: If True, also use LLM-as-judge for quality scoring
    
    Returns:
        Updated EvalResult with checks and score
    """
    checks: Dict[str, bool] = {}
    errors: list[str] = []
    
    if not result.output:
        result.passed = False
        result.score = 0.0
        result.errors = ["No output to evaluate"]
        result.checks = checks
        return result
    
    # Check 1: JSON validity
    parsed_json, json_error = extract_json_from_text(result.output)
    if json_error:
        checks["json_valid"] = False
        errors.append(json_error)
        result.passed = False
        result.score = 0.0
        result.errors = errors
        result.checks = checks
        return result
    
    checks["json_valid"] = True
    
    if parsed_json is None:
        result.passed = False
        result.score = 0.0
        result.errors = ["Could not parse JSON"]
        result.checks = checks
        return result
    
    # Check 2: Required fields
    required_fields = list(task_spec.output_schema.keys())
    all_fields_present = True
    for field in required_fields:
        exists = check_field_exists(parsed_json, field)
        checks[f"field_{field}_present"] = exists
        if not exists:
            all_fields_present = False
            errors.append(f"Missing required field: {field}")
    
    if not all_fields_present:
        result.passed = False
        result.score = 0.3  # Partial credit for valid JSON
        result.errors = errors
        result.checks = checks
        return result
    
    # Check 3: Type checking
    all_types_correct = True
    for field, expected_type in task_spec.output_schema.items():
        type_correct = check_field_type(parsed_json, field, expected_type)
        checks[f"field_{field}_type"] = type_correct
        if not type_correct:
            all_types_correct = False
            errors.append(
                f"Field '{field}' has wrong type. Expected {expected_type}, "
                f"got {type(parsed_json[field]).__name__}"
            )
    
    if not all_types_correct:
        result.passed = False
        result.score = 0.6  # Partial credit for valid JSON + fields
        result.errors = errors
        result.checks = checks
        return result
    
    # Check 4: Constraints
    constraints_passed, constraint_errors = check_constraints(parsed_json, task_spec)
    checks["constraints_satisfied"] = constraints_passed
    if not constraints_passed:
        errors.extend(constraint_errors)
        result.passed = False
        result.score = 0.8  # Close, but constraints failed
        result.errors = errors
        result.checks = checks
        return result
    
    # All checks passed!
    result.passed = True
    result.score = 1.0
    result.errors = []
    result.checks = checks
    
    # Optionally use LLM-as-judge for quality assessment
    if use_llm_judge and case and result.output:
        try:
            from app.compiler.llm_judge import judge_result
            
            judge_result_dict = judge_result(
                task_spec=task_spec,
                case=case,
                output=result.output,
            )
            
            # Update result with judge scores
            result.judge_score = judge_result_dict["judge_score"]
            result.judge_feedback = judge_result_dict["judge_feedback"]
            result.judge_tokens = judge_result_dict["judge_tokens"]
            result.judge_cost = judge_result_dict["judge_cost"]
            
            # Optionally combine scores (weighted average)
            # Default: 70% deterministic, 30% judge
            deterministic_weight = float(os.getenv("EVAL_DETERMINISTIC_WEIGHT", "0.7"))
            judge_weight = 1.0 - deterministic_weight
            
            combined_score = (
                result.score * deterministic_weight +
                result.judge_score * judge_weight
            )
            result.score = combined_score
            
        except Exception as e:
            # If judge fails, log but don't fail the evaluation
            result.judge_feedback = f"Judge evaluation failed: {str(e)}"
            result.judge_score = None
    
    return result


def aggregate_score(results: list[EvalResult]) -> float:
    """
    Calculate aggregate score from all eval results.
    
    Simple average of individual scores.
    
    Args:
        results: List of EvalResult objects
    
    Returns:
        Average score (0.0 to 1.0)
    """
    if not results:
        return 0.0
    
    total = sum(r.score for r in results)
    return total / len(results)
