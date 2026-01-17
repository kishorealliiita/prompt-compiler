"""
Test the generated prompt with real incident logs.

This script demonstrates how to use the optimized prompt in a real-world scenario.
"""

import os
import json
from pathlib import Path

from app.llm import get_llm, invoke_llm
from rich.console import Console
from rich.json import JSON
from rich.panel import Panel

console = Console()


def test_prompt_with_logs(prompt_path: str = None, case_index: int = 0):
    """
    Test the generated prompt with sample incident logs.
    
    Args:
        prompt_path: Path to the prompt file (defaults to latest run)
        case_index: Which eval case to use (default: 0)
    """
    
    # Find the latest prompt if not specified
    if prompt_path is None:
        runs_dir = Path("outputs/runs")
        if runs_dir.exists():
            # Find the most recent run
            runs = sorted(runs_dir.glob("run_*"), reverse=True)
            if runs:
                prompt_path = runs[0] / "final_prompt.txt"
            else:
                console.print("[red]No compilation runs found![/red]")
                console.print("[yellow]Run the compiler first: python -m app.main compile ...[/yellow]")
                return
        else:
            console.print("[red]No runs directory found![/red]")
            return
    else:
        prompt_path = Path(prompt_path)
    
    if not prompt_path.exists():
        console.print(f"[red]Prompt file not found: {prompt_path}[/red]")
        console.print("[yellow]Run the compiler first to generate a prompt![/yellow]")
        return
    
    prompt = prompt_path.read_text()
    console.print("[green]✓[/green] Loaded prompt from compilation run\n")
    
    # Load sample incident logs
    cases_path = Path("evals/cases/incident_summary.json")
    with open(cases_path) as f:
        cases = json.load(f)
    
    # Use the specified case
    if case_index >= len(cases):
        console.print(f"[red]Case index {case_index} out of range (max: {len(cases)-1})[/red]")
        return
    
    test_case = cases[case_index]
    incident_logs = test_case["input"]
    
    console.print(f"[dim]Using case: {test_case['id']}[/dim]")
    if test_case.get("notes"):
        console.print(f"[dim]Expected: {test_case['notes']}[/dim]\n")
    
    console.print(Panel(
        f"[bold]Incident Logs:[/bold]\n\n{incident_logs}",
        title="Input",
        border_style="blue"
    ))
    
    # Replace the placeholder in the prompt
    full_prompt = prompt.replace("[INSERT INCIDENT LOGS HERE]", incident_logs)
    
    console.print("\n[cyan]Calling LLM with the optimized prompt...[/cyan]\n")
    
    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        console.print("[red]Error: OPENAI_API_KEY not set[/red]")
        console.print("[yellow]Set it with: export OPENAI_API_KEY='your-key'[/yellow]")
        return
    
    try:
        # Get LLM and invoke
        llm = get_llm(temperature=0.0)  # Deterministic for testing
        
        response = invoke_llm(
            llm=llm,
            system_prompt="You are a helpful assistant that follows instructions precisely.",
            user_prompt=full_prompt,
        )
        
        console.print(Panel(
            response,
            title="LLM Response",
            border_style="green"
        ))
        
        # Try to parse as JSON
        console.print("\n[cyan]Parsing JSON response...[/cyan]\n")
        try:
            # Remove markdown code fences if present
            json_text = response
            if "```json" in response:
                json_text = response.split("```json")[1].split("```")[0].strip()
            elif "```" in response:
                json_text = response.split("```")[1].split("```")[0].strip()
            
            parsed = json.loads(json_text)
            
            console.print(Panel(
                JSON(json.dumps(parsed, indent=2)),
                title="Parsed JSON",
                border_style="green"
            ))
            
            # Validate structure
            console.print("\n[cyan]Validating structure...[/cyan]\n")
            required_fields = ["root_cause", "impact", "next_actions", "confidence"]
            missing = [f for f in required_fields if f not in parsed]
            
            if missing:
                console.print(f"[red]❌ Missing fields: {missing}[/red]")
            else:
                console.print("[green]✅ All required fields present[/green]")
            
            # Check types
            checks = []
            if isinstance(parsed.get("root_cause"), str):
                checks.append("✅ root_cause is string")
            else:
                checks.append("❌ root_cause is not string")
            
            if isinstance(parsed.get("impact"), str):
                checks.append("✅ impact is string")
            else:
                checks.append("❌ impact is not string")
            
            if isinstance(parsed.get("next_actions"), list) and len(parsed.get("next_actions", [])) > 0:
                checks.append("✅ next_actions is non-empty array")
            else:
                checks.append("❌ next_actions is not a non-empty array")
            
            conf = parsed.get("confidence")
            if isinstance(conf, (int, float)) and 0.0 <= conf <= 1.0:
                checks.append(f"✅ confidence is valid float: {conf}")
            else:
                checks.append(f"❌ confidence is invalid: {conf}")
            
            for check in checks:
                console.print(check)
            
        except json.JSONDecodeError as e:
            console.print(f"[red]❌ Failed to parse JSON: {e}[/red]")
            console.print("[yellow]The response might not be valid JSON[/yellow]")
        
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        import traceback
        console.print(f"[dim]{traceback.format_exc()}[/dim]")


if __name__ == "__main__":
    console.print("[bold]🧪 Testing Optimized Prompt with Real Incident Logs[/bold]\n")
    test_prompt_with_logs()
