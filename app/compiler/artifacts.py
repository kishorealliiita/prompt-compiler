"""
Artifacts Writer - Saves compilation runs to disk.

This component writes the history of each compilation run so you can:
- Inspect what happened
- Debug issues
- Track improvements over time
- Reproduce results
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from app.schemas import CompilerState, RunArtifact


def save_run_artifact(state: CompilerState, output_dir: Path, run_id: str) -> Path:
    """
    Save a complete compilation run to disk.
    
    Creates a directory structure like:
    outputs/runs/
      run_20240101_120000/
        state.json
        iterations/
          iteration_0.json
          iteration_1.json
        final_prompt.txt
        report.md
    
    Args:
        state: The final compiler state
        output_dir: Base directory for outputs
        run_id: Unique identifier for this run
    
    Returns:
        Path to the run directory
    """
    # Create run directory
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    iterations_dir = run_dir / "iterations"
    iterations_dir.mkdir(exist_ok=True)
    
    # Save final state as JSON
    state_dict = state.model_dump(mode="json", exclude={"task_spec", "eval_cases"})
    state_file = run_dir / "state.json"
    with open(state_file, "w") as f:
        json.dump(state_dict, f, indent=2)
    
    # Save final prompt
    if state.current_prompt:
        prompt_file = run_dir / "final_prompt.txt"
        prompt_file.write_text(state.current_prompt)
    
    # Import cost formatter
    from app.cost_tracker import format_cost
    
    # Create a simple report
    report_lines = [
        f"# Compilation Run: {run_id}",
        "",
        f"**Task:** {state.task_spec.task_name if state.task_spec else 'Unknown'}",
        f"**Final Score:** {state.aggregate_score:.2%}",
        f"**Iterations:** {state.iteration}",
        f"**Status:** {state.completion_reason or 'Unknown'}",
        "",
        "## Cost Summary",
        "",
        f"**Total Tokens:** {state.total_tokens:,}",
        f"**Total Cost:** {format_cost(state.total_cost)}",
        "",
        "### Cost by Iteration",
        "",
    ]
    
    # Add iteration costs
    if state.iteration_costs:
        for cost_info in state.iteration_costs:
            report_lines.append(
                f"- **Iteration {cost_info.get('iteration', '?')}:** "
                f"{cost_info.get('tokens', 0):,} tokens, "
                f"{format_cost(cost_info.get('cost', 0.0))} "
                f"({cost_info.get('cases', 0)} cases)"
            )
    else:
        report_lines.append("- No cost data available")
    
    report_lines.extend([
        "",
        "## Summary",
        "",
        f"Compilation {'succeeded' if state.is_complete and state.aggregate_score >= state.min_score else 'did not meet threshold'}.",
        "",
        "## Final Prompt",
        "",
        "```",
        state.current_prompt or "No prompt generated",
        "```",
        "",
        "## Evaluation Results",
        "",
    ])
    
    if state.eval_results:
        for result in state.eval_results:
            status = "✅ PASS" if result.passed else "❌ FAIL"
            report_lines.append(f"### {result.case_id} - {status}")
            report_lines.append(f"**Score:** {result.score:.2%}")
            if result.tokens_used:
                tokens = result.tokens_used
                report_lines.append(
                    f"**Tokens:** {tokens.get('total_tokens', 0):,} "
                    f"(prompt: {tokens.get('prompt_tokens', 0):,}, "
                    f"completion: {tokens.get('completion_tokens', 0):,})"
                )
            if result.cost > 0:
                report_lines.append(f"**Cost:** {format_cost(result.cost)}")
            if result.errors:
                report_lines.append("**Errors:**")
                for error in result.errors:
                    report_lines.append(f"- {error}")
            report_lines.append("")
    
    report_file = run_dir / "report.md"
    report_file.write_text("\n".join(report_lines))
    
    return run_dir


def generate_run_id() -> str:
    """Generate a unique run ID based on timestamp."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"run_{timestamp}"
