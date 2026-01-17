"""
Simple demo: Show how the prompt works without needing API key.

This demonstrates the concept without making actual LLM calls.
"""

import json
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.json import JSON

console = Console()


def demo_prompt_usage():
    """Demonstrate how the optimized prompt would be used."""
    
    # Load the prompt
    prompt_path = Path("outputs/runs/run_20260117_210042/final_prompt.txt")
    if not prompt_path.exists():
        console.print("[yellow]No prompt found. This is a conceptual demo.[/yellow]\n")
        prompt_template = """Summarize the following incident logs into a concise JSON object...
[INSERT INCIDENT LOGS HERE]"""
    else:
        prompt_template = prompt_path.read_text()
    
    # Sample incident log
    incident_log = "Service checkout started timing out after deploy 1.2.7. 5xx increased to 12%. DB connections saturated."
    
    # Show the full prompt
    full_prompt = prompt_template.replace("[INSERT INCIDENT LOGS HERE]", incident_log)
    
    console.print(Panel(
        incident_log,
        title="📋 Real Incident Log",
        border_style="blue"
    ))
    
    console.print("\n[bold]🔧 How the Prompt Works:[/bold]\n")
    
    console.print("1. [cyan]Load the optimized prompt[/cyan] (from compilation run)")
    console.print("2. [cyan]Insert the incident logs[/cyan] into the prompt")
    console.print("3. [cyan]Send to LLM[/cyan] for processing")
    console.print("4. [cyan]Parse JSON response[/cyan] and validate structure\n")
    
    console.print(Panel(
        full_prompt[:500] + "...",
        title="Full Prompt (truncated)",
        border_style="dim"
    ))
    
    # Show expected output
    expected_output = {
        "root_cause": "Database connection pool saturation following deployment 1.2.7, likely due to connection leak or increased load",
        "impact": "Checkout service experiencing timeouts, 12% of requests returning 5xx errors, affecting user checkout flow",
        "next_actions": [
            "Rollback deployment 1.2.7",
            "Check database connection pool metrics",
            "Review deployment changes for connection leaks",
            "Scale database connection pool if needed"
        ],
        "confidence": 0.85
    }
    
    console.print("\n[bold]✅ Expected Output:[/bold]\n")
    console.print(Panel(
        JSON(json.dumps(expected_output, indent=2)),
        title="Structured JSON Response",
        border_style="green"
    ))
    
    console.print("\n[bold]💡 Real-World Use Case:[/bold]\n")
    console.print("""
This prompt would be used in your incident management system:

1. [cyan]Incident occurs[/cyan] → System receives logs
2. [cyan]Auto-summarize[/cyan] → Use optimized prompt to extract key info
3. [cyan]Structured data[/cyan] → Parse JSON response
4. [cyan]On-call dashboard[/cyan] → Display root_cause, impact, next_actions
5. [cyan]Automated actions[/cyan] → Use next_actions for runbooks

The prompt compiler ensures:
  ✅ Output is always valid JSON
  ✅ All required fields are present
  ✅ Types are correct (confidence is float, next_actions is array)
  ✅ Structure is consistent for downstream processing
    """)
    
    console.print("\n[yellow]💻 To test with real LLM:[/yellow]")
    console.print("  1. Set OPENAI_API_KEY environment variable")
    console.print("  2. Run: python test_prompt.py")


if __name__ == "__main__":
    console.print("[bold]🎯 Prompt Compiler - Real-World Demo[/bold]\n")
    demo_prompt_usage()
