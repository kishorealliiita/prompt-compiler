"""
CLI entrypoint for the Prompt Compiler.

This module provides the command-line interface for running compilations.
"""

import argparse
import json
from pathlib import Path

import yaml
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from app.compiler import artifacts
from app.graph import run_compilation
from app.schemas import EvalCase, TaskSpec

console = Console()


def load_task_spec(path: Path) -> dict:
    """Load a task specification from a YAML file."""
    with open(path) as f:
        data = yaml.safe_load(f)
    return data


def load_eval_cases(path: Path) -> list[dict]:
    """Load eval cases from a JSON file."""
    with open(path) as f:
        data = json.load(f)
    return data


def print_results(state, console: Console):
    """Print compilation results in a nice format."""
    console.print("\n[bold green]Compilation Complete![/bold green]\n")
    
    # Summary table
    table = Table(title="Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")
    
    from app.cost_tracker import format_cost
    
    table.add_row("Final Score", f"{state.aggregate_score:.2%}")
    table.add_row("Iterations", str(state.iteration))
    table.add_row("Status", state.completion_reason or "Unknown")
    table.add_row("Cases Tested", str(len(state.eval_results)))
    table.add_row("Cases Passed", str(sum(1 for r in state.eval_results if r.passed)))
    table.add_row("Total Tokens", f"{state.total_tokens:,}")
    table.add_row("Total Cost", format_cost(state.total_cost))
    
    console.print(table)
    
    # Results table
    if state.eval_results:
        results_table = Table(title="Evaluation Results")
        results_table.add_column("Case ID", style="cyan")
        results_table.add_column("Status", style="green")
        results_table.add_column("Score", style="yellow")
        results_table.add_column("Errors", style="red")
        
        for result in state.eval_results:
            status = "✅ PASS" if result.passed else "❌ FAIL"
            errors = "; ".join(result.errors[:2]) if result.errors else "None"
            if len(result.errors) > 2:
                errors += f" (+{len(result.errors) - 2} more)"
            
            results_table.add_row(
                result.case_id,
                status,
                f"{result.score:.2%}",
                errors,
            )
        
        console.print("\n")
        console.print(results_table)
    
    # Final prompt
    if state.current_prompt:
        console.print("\n[bold]Final Prompt:[/bold]")
        console.print(f"[dim]{state.current_prompt}[/dim]\n")


def compile_command(args):
    """Execute the compile command."""
    # Load inputs
    task_spec_path = Path(args.task)
    cases_path = Path(args.cases)
    output_dir = Path(args.out)
    
    if not task_spec_path.exists():
        console.print(f"[red]Error: Task spec not found: {task_spec_path}[/red]")
        return 1
    
    if not cases_path.exists():
        console.print(f"[red]Error: Eval cases not found: {cases_path}[/red]")
        return 1
    
    console.print(f"[cyan]Loading task spec from {task_spec_path}[/cyan]")
    task_spec_dict = load_task_spec(task_spec_path)
    
    console.print(f"[cyan]Loading eval cases from {cases_path}[/cyan]")
    eval_cases_dict = load_eval_cases(cases_path)
    
    # Validate
    try:
        task_spec = TaskSpec(**task_spec_dict)
        eval_cases = [EvalCase(**case) for case in eval_cases_dict]
    except Exception as e:
        console.print(f"[red]Error validating inputs: {e}[/red]")
        return 1
    
    console.print(f"[green]✓[/green] Loaded {len(eval_cases)} eval cases")
    console.print(f"[green]✓[/green] Task: {task_spec.task_name}\n")
    
    # Run compilation
    console.print("[bold]Starting compilation...[/bold]\n")
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Compiling...", total=None)
        
        try:
            final_state = run_compilation(
                task_spec_dict,
                eval_cases_dict,
                max_iterations=args.max_iters,
                min_score=args.min_score,
            )
            
            progress.update(task, completed=True)
        except Exception as e:
            console.print(f"\n[red]Error during compilation: {e}[/red]")
            import traceback
            console.print(f"[dim]{traceback.format_exc()}[/dim]")
            return 1
    
    # Print results
    print_results(final_state, console)
    
    # Save artifacts
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        run_id = artifacts.generate_run_id()
        run_dir = artifacts.save_run_artifact(final_state, output_dir, run_id)
        console.print(f"\n[green]✓[/green] Artifacts saved to: {run_dir}")
    
    return 0


def main():
    """Main CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Prompt Compiler - Eval-driven prompt optimization using LangGraph"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Compile command
    compile_parser = subparsers.add_parser("compile", help="Compile a prompt for a task")
    compile_parser.add_argument(
        "--task",
        type=str,
        required=True,
        help="Path to task specification YAML file",
    )
    compile_parser.add_argument(
        "--cases",
        type=str,
        required=True,
        help="Path to eval cases JSON file",
    )
    compile_parser.add_argument(
        "--max-iters",
        type=int,
        default=6,
        help="Maximum number of iterations (default: 6)",
    )
    compile_parser.add_argument(
        "--min-score",
        type=float,
        default=0.90,
        help="Minimum score threshold (default: 0.90)",
    )
    compile_parser.add_argument(
        "--out",
        type=str,
        default="outputs/runs",
        help="Output directory for artifacts (default: outputs/runs)",
    )
    
    args = parser.parse_args()
    
    if args.command == "compile":
        return compile_command(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    exit(main())
