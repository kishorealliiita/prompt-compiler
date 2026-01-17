"""
Reflector - Analyzes failures and suggests prompt improvements.

This component uses an LLM to:
1. Understand why the prompt failed
2. Identify specific issues
3. Suggest concrete improvements

This is the "learning" step - we're using AI to improve AI prompts.
"""

from pathlib import Path

from app.llm import get_llm, invoke_llm
from app.schemas import CompilerState, ReflectionResult, TaskSpec


def load_prompt_template(template_name: str) -> str:
    """Load a prompt template from the prompts directory."""
    template_path = Path(__file__).parent.parent / "prompts" / template_name
    return template_path.read_text().strip()


def create_failure_summary(state: CompilerState) -> str:
    """
    Create a human-readable summary of failures.
    
    This helps the reflector understand what went wrong.
    """
    if not state.eval_results:
        return "No evaluation results available."
    
    total_cases = len(state.eval_results)
    passed_cases = sum(1 for r in state.eval_results if r.passed)
    failed_cases = total_cases - passed_cases
    
    summary_lines = [
        f"Evaluation Results: {passed_cases}/{total_cases} cases passed",
        f"Aggregate Score: {state.aggregate_score:.2f}",
        "",
        "Failed Cases:",
    ]
    
    for result in state.eval_results:
        if not result.passed:
            summary_lines.append(f"\nCase {result.case_id}:")
            summary_lines.append(f"  Input: {result.input[:100]}...")
            summary_lines.append(f"  Score: {result.score:.2f}")
            if result.errors:
                summary_lines.append(f"  Errors:")
                for error in result.errors:
                    summary_lines.append(f"    - {error}")
            if result.checks:
                failed_checks = [k for k, v in result.checks.items() if not v]
                if failed_checks:
                    summary_lines.append(f"  Failed Checks: {', '.join(failed_checks)}")
    
    return "\n".join(summary_lines)


def reflect_on_failures(state: CompilerState) -> ReflectionResult:
    """
    Analyze failures and generate suggestions for improvement.
    
    This uses an LLM to understand what went wrong and how to fix it.
    It's like having an expert code reviewer for your prompts.
    
    Args:
        state: The current compiler state with eval results
    
    Returns:
        ReflectionResult with analysis and suggestions
    """
    if not state.task_spec:
        raise ValueError("Cannot reflect without task spec")
    
    if not state.current_prompt:
        raise ValueError("Cannot reflect without current prompt")
    
    # Load the refinement system prompt
    refine_system = load_prompt_template("refine_system.txt")
    
    # Create the reflection prompt
    failure_summary = create_failure_summary(state)
    
    # Format task spec details
    constraints_text = "\n".join(f"- {c}" for c in state.task_spec.constraints)
    schema_text = "\n".join(f"- {field}: {type_hint}" for field, type_hint in state.task_spec.output_schema.items())
    
    user_prompt = f"""Current Prompt:
{state.current_prompt}

Task Specification:
- Name: {state.task_spec.task_name}
- Description: {state.task_spec.description}
- Constraints:
{constraints_text}
- Schema:
{schema_text}

Failure Summary:
{failure_summary}

Please analyze the failures and generate an improved prompt that addresses all the issues identified above."""
    
    # Get LLM instance
    llm = get_llm(temperature=0.3)  # Lower temperature for more focused analysis
    
    # Invoke the LLM
    improved_prompt = invoke_llm(
        llm=llm,
        system_prompt=refine_system,
        user_prompt=user_prompt,
    )
    
    # For now, we'll extract the analysis from a structured format
    # In a more advanced version, we could use structured outputs
    # to get separate analysis and suggestions
    
    # Create a simple analysis based on common patterns
    analysis = f"Prompt failed {len([r for r in state.eval_results if not r.passed])} out of {len(state.eval_results)} cases. "
    analysis += f"Common issues: {', '.join(set(error for r in state.eval_results for error in r.errors[:1]))}"
    
    suggestions = [
        "Review and strengthen JSON format requirements",
        "Add explicit examples of correct output format",
        "Clarify constraint requirements in the prompt",
    ]
    
    return ReflectionResult(
        failure_analysis=analysis,
        suggested_changes=suggestions,
        confidence=0.7,
    )


def refine_prompt(state: CompilerState) -> str:
    """
    Generate a refined prompt based on reflection.
    
    This is a convenience function that combines reflection and prompt generation.
    
    Args:
        state: The current compiler state
    
    Returns:
        The refined prompt text
    """
    reflection = reflect_on_failures(state)
    
    # Use the reflection to generate a new prompt
    # For simplicity, we'll use the LLM to generate the refined prompt
    refine_system = load_prompt_template("refine_system.txt")
    
    failure_summary = create_failure_summary(state)
    
    if not state.task_spec or not state.current_prompt:
        raise ValueError("Cannot refine without task spec and current prompt")
    
    constraints_text = "\n".join(f"- {c}" for c in state.task_spec.constraints)
    schema_text = "\n".join(f"- {field}: {type_hint}" for field, type_hint in state.task_spec.output_schema.items())
    
    user_prompt = f"""Current Prompt:
{state.current_prompt}

Task Specification:
- Name: {state.task_spec.task_name}
- Description: {state.task_spec.description}
- Constraints:
{constraints_text}
- Schema:
{schema_text}

Failure Summary:
{failure_summary}

Generate an improved prompt that fixes all the issues."""
    
    llm = get_llm(temperature=0.3)
    refined_prompt = invoke_llm(
        llm=llm,
        system_prompt=refine_system,
        user_prompt=user_prompt,
    )
    
    return refined_prompt.strip()
