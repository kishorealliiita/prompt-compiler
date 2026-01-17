"""
LangGraph Workflow - The core compilation loop.

This module implements the main workflow using LangGraph.

LangGraph Concepts You'll Learn:
1. StateGraph: The graph that defines your workflow
2. Nodes: Functions that process state
3. Edges: Connections between nodes (can be conditional)
4. State: TypedDict that flows through the graph
5. Conditional Routing: Making decisions based on state

The workflow:
  Generate → Validate → Run & Eval → [Check Score]
                                    ├─ score >= min → Done
                                    ├─ score < 0.5 (iter 1) → Generate Alternative → Validate → Run & Eval
                                    └─ Otherwise → Reflect → Refine → Validate → Loop
"""

import os
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from app.compiler import artifacts, evaluator, generator, reflector, runner
from app.schemas import CompilerState


def reducer(left: list, right: list) -> list:
    """
    Reducer function for list fields in state.
    
    LangGraph uses reducers to merge list updates.
    This one replaces the list entirely (you could also append, etc.)
    """
    return right if right else left


# LangGraph uses TypedDict for state management
# This defines the shape of data that flows through the graph
# Each node can read from and write to this state
class GraphState(TypedDict):
    """
    The state that flows through the LangGraph workflow.
    
    In LangGraph, state is immutable. Nodes return partial updates
    that get merged into the state. This is why we use Annotated
    with a reducer function for lists.
    """
    # Current prompt being tested
    current_prompt: str | None
    
    # Iteration tracking
    iteration: int
    max_iterations: int
    
    # Evaluation results
    # Annotated tells LangGraph how to merge list updates
    eval_results: Annotated[list, reducer]  # list[dict] representing EvalResult
    aggregate_score: float
    
    # Failure analysis
    failure_summary: str | None
    
    # Task and cases (these don't change during the loop)
    task_spec: dict  # TaskSpec as dict
    eval_cases: Annotated[list, reducer]  # list[dict] representing EvalCase
    min_score: float
    
    # Status
    is_complete: bool
    completion_reason: str | None
    
    # Cost tracking
    total_tokens: int
    total_cost: float
    iteration_costs: Annotated[list, reducer]  # List of cost dicts per iteration


def convert_state_to_compiler_state(state: GraphState) -> CompilerState:
    """Convert GraphState (dict-based) to CompilerState (Pydantic model)."""
    from app.schemas import EvalCase, EvalResult, TaskSpec
    
    return CompilerState(
        current_prompt=state.get("current_prompt"),
        iteration=state.get("iteration", 0),
        max_iterations=state.get("max_iterations", 6),
        eval_results=[EvalResult(**r) if isinstance(r, dict) else r for r in state.get("eval_results", [])],
        aggregate_score=state.get("aggregate_score", 0.0),
        failure_summary=state.get("failure_summary"),
        task_spec=TaskSpec(**state["task_spec"]) if state.get("task_spec") else None,
        eval_cases=[EvalCase(**c) if isinstance(c, dict) else c for c in state.get("eval_cases", [])],
        min_score=state.get("min_score", 0.90),
        is_complete=state.get("is_complete", False),
        completion_reason=state.get("completion_reason"),
        total_tokens=state.get("total_tokens", 0),
        total_cost=state.get("total_cost", 0.0),
        iteration_costs=state.get("iteration_costs", []),
    )


def convert_compiler_state_to_graph_state(state: CompilerState) -> GraphState:
    """Convert CompilerState (Pydantic) to GraphState (dict)."""
    return {
        "current_prompt": state.current_prompt,
        "iteration": state.iteration,
        "max_iterations": state.max_iterations,
        "eval_results": [r.model_dump() if hasattr(r, "model_dump") else r for r in state.eval_results],
        "aggregate_score": state.aggregate_score,
        "failure_summary": state.failure_summary,
        "task_spec": state.task_spec.model_dump() if state.task_spec else None,
        "eval_cases": [c.model_dump() if hasattr(c, "model_dump") else c for c in state.eval_cases],
        "min_score": state.min_score,
        "is_complete": state.is_complete,
        "completion_reason": state.completion_reason,
        "total_tokens": state.total_tokens,
        "total_cost": state.total_cost,
        "iteration_costs": [c if isinstance(c, dict) else c for c in state.iteration_costs],
    }


# ============================================================================
# NODES - These are the functions that process state
# ============================================================================

def generate_prompt_node(state: GraphState) -> GraphState:
    """
    Node 1: Generate the initial prompt.
    
    This node runs only if we don't have a prompt yet (first iteration).
    It uses the task spec to generate an initial prompt.
    
    In LangGraph, nodes:
    - Receive the full state as input
    - Return a partial state update (dict with only changed fields)
    - The framework merges the update into the state
    """
    compiler_state = convert_state_to_compiler_state(state)
    
    # Only generate if we don't have a prompt
    if compiler_state.current_prompt:
        return {}  # No update needed
    
    if not compiler_state.task_spec:
        raise ValueError("Cannot generate prompt without task spec")
    
    # Generate the prompt
    prompt = generator.generate_initial_prompt(compiler_state.task_spec)
    
    return {
        "current_prompt": prompt,
        "iteration": 1,
    }


def validate_prompt_node(state: GraphState) -> GraphState:
    """
    Node 2: Validate the prompt before running.
    
    This node checks if the prompt meets certain criteria:
    - Length (not too long, which could cause issues)
    - Basic structure validation
    
    This is a good example of adding validation logic to your workflow.
    In LangGraph, you can add nodes anywhere in the flow to check/modify state.
    
    Returns:
        State update with validation results (or empty if all good)
    """
    compiler_state = convert_state_to_compiler_state(state)
    
    if not compiler_state.current_prompt:
        raise ValueError("Cannot validate without a prompt")
    
    prompt = compiler_state.current_prompt
    validation_warnings = []
    
    # Check 1: Prompt length (characters)
    # Most LLMs have context limits, very long prompts can be problematic
    MAX_PROMPT_LENGTH = 8000  # characters (roughly ~2000 tokens)
    prompt_length = len(prompt)
    
    if prompt_length > MAX_PROMPT_LENGTH:
        validation_warnings.append(
            f"Prompt is very long ({prompt_length} chars, max recommended: {MAX_PROMPT_LENGTH}). "
            "This may cause issues with some models."
        )
        # In production, you might want to truncate or raise an error
        # For now, we'll just warn and continue
    
    # Check 2: Ensure prompt has some content
    if len(prompt.strip()) < 50:
        raise ValueError("Prompt is too short - likely invalid")
    
    # Check 3: Ensure prompt has placeholder or will be formatted
    has_placeholder = (
        "{incident_logs}" in prompt or
        "[INSERT INCIDENT LOGS HERE]" in prompt or
        "[INSERT INCIDENT LOG HERE]" in prompt
    )
    
    if not has_placeholder:
        # This is okay - runner will add section header
        # But we can note it
        pass
    
    # Store validation info in state (for debugging/logging)
    validation_info = {
        "length": prompt_length,
        "warnings": validation_warnings,
        "has_placeholder": has_placeholder,
    }
    
    # Return state update
    # In this case, we're not modifying state, just validating
    # But we could add validation metadata if needed
    if validation_warnings:
        # Log warnings (in production, you'd use proper logging)
        print(f"⚠️  Validation warnings: {', '.join(validation_warnings)}")
    
    return {}  # No state changes needed, validation passed


def run_and_evaluate_node(state: GraphState) -> GraphState:
    """
    Node 3: Run the prompt and evaluate results.
    
    This node:
    1. Runs the current prompt against all eval cases
    2. Evaluates each result
    3. Calculates aggregate score
    
    This is where we test if our prompt works!
    """
    compiler_state = convert_state_to_compiler_state(state)
    
    if not compiler_state.current_prompt:
        raise ValueError("Cannot run without a prompt")
    
    if not compiler_state.task_spec:
        raise ValueError("Cannot evaluate without task spec")
    
    # Run prompt on all cases
    # Use streaming for better UX (can be made configurable)
    # For now, disable streaming during compilation to keep output clean
    # Set stream=True to see streaming progress
    results = runner.run_prompt_on_cases(
        compiler_state.current_prompt,
        compiler_state.eval_cases,
        stream=False,  # Set to True to enable streaming during compilation
        show_progress=False,  # Set to True to show progress
    )
    
    # Check if LLM judge should be used
    use_llm_judge = os.getenv("USE_LLM_JUDGE", "false").lower() == "true"
    
    # Evaluate each result
    # Need to match results with cases for LLM judge
    case_map = {case.id: case for case in compiler_state.eval_cases}
    evaluated_results = []
    for result in results:
        case = case_map.get(result.case_id)
        evaluated = evaluator.evaluate_result(
            result=result,
            task_spec=compiler_state.task_spec,
            case=case,
            use_llm_judge=use_llm_judge,
        )
        evaluated_results.append(evaluated)
    
    # Calculate aggregate score
    score = evaluator.aggregate_score(evaluated_results)
    
    # Calculate costs for this iteration
    iteration_tokens = sum(
        r.tokens_used.get("total_tokens", 0) if r.tokens_used else 0
        for r in evaluated_results
    )
    iteration_cost = sum(r.cost for r in evaluated_results)
    
    # Add judge costs if used
    if use_llm_judge:
        judge_tokens = sum(
            r.judge_tokens.get("total_tokens", 0) if r.judge_tokens else 0
            for r in evaluated_results
        )
        judge_cost = sum(r.judge_cost for r in evaluated_results)
        iteration_tokens += judge_tokens
        iteration_cost += judge_cost
    
    # Get current totals from state
    current_total_tokens = state.get("total_tokens", 0)
    current_total_cost = state.get("total_cost", 0.0)
    current_iteration_costs = state.get("iteration_costs", [])
    
    # Add this iteration's costs
    iteration_cost_info = {
        "iteration": compiler_state.iteration,
        "tokens": iteration_tokens,
        "cost": iteration_cost,
        "cases": len(evaluated_results),
    }
    
    return {
        "eval_results": [r.model_dump() for r in evaluated_results],
        "aggregate_score": score,
        "total_tokens": current_total_tokens + iteration_tokens,
        "total_cost": current_total_cost + iteration_cost,
        "iteration_costs": current_iteration_costs + [iteration_cost_info],
    }


def check_score_and_route(state: GraphState) -> Literal["done", "try_alternative", "reflect"]:
    """
    Routing function: Check score and decide next step.
    
    This routing function implements conditional logic:
    - If score >= min_score → done
    - If score < 0.5 and iteration == 1 → try alternative strategy (only once)
    - Otherwise → reflect and refine
    
    This demonstrates conditional routing based on state values.
    The key insight: we only try alternative on the FIRST iteration if score is low.
    
    Returns:
        "done" if we should stop
        "try_alternative" if we should try alternative generation (only once)
        "reflect" if we should continue with normal refinement
    """
    compiler_state = convert_state_to_compiler_state(state)
    
    # Check if we've met the score threshold
    if compiler_state.aggregate_score >= compiler_state.min_score:
        return "done"
    
    # Check if we've hit max iterations
    if compiler_state.iteration >= compiler_state.max_iterations:
        return "done"
    
    # NEW: If score is very low (< 0.5) and it's the FIRST iteration, try alternative
    # We only try alternative once (on iteration 1) to avoid infinite loops
    if compiler_state.aggregate_score < 0.5 and compiler_state.iteration == 1:
        # Check failure_summary to see if we already tried alternative
        # If failure_summary mentions "alternative", we've already tried it
        if compiler_state.failure_summary and "alternative" in compiler_state.failure_summary.lower():
            # Already tried alternative, go to normal refinement
            return "reflect"
        # First time seeing low score on iteration 1, try alternative
        return "try_alternative"
    
    # Otherwise, continue with normal reflection
    return "reflect"


def check_completion_node(state: GraphState) -> Literal["done", "reflect"]:
    """
    Routing function: Check if we're done (conditional routing).
    
    This is a simpler routing function used after alternative generation.
    It only checks completion, not alternative strategy.
    
    Returns:
        "done" if we should stop, "reflect" if we should continue
    """
    compiler_state = convert_state_to_compiler_state(state)
    
    # Check if we've met the score threshold
    if compiler_state.aggregate_score >= compiler_state.min_score:
        return "done"
    
    # Check if we've hit max iterations
    if compiler_state.iteration >= compiler_state.max_iterations:
        return "done"
    
    # Otherwise, continue to reflection
    return "reflect"


def reflect_failures_node(state: GraphState) -> GraphState:
    """
    Node 4: Reflect on failures and generate improvement suggestions.
    
    This node analyzes what went wrong and prepares for refinement.
    It doesn't modify the prompt yet - that happens in the refine node.
    """
    compiler_state = convert_state_to_compiler_state(state)
    
    # Create failure summary
    failure_summary = reflector.create_failure_summary(compiler_state)
    
    return {
        "failure_summary": failure_summary,
    }


def generate_alternative_prompt_node(state: GraphState) -> GraphState:
    """
    Node: Generate prompt using alternative strategy.
    
    This node is called when the initial prompt performs poorly (score < 0.5).
    It uses a different generation strategy:
    - More structured approach
    - Explicit examples
    - Lower temperature
    - Template-based
    
    This demonstrates conditional branching in LangGraph workflows.
    """
    compiler_state = convert_state_to_compiler_state(state)
    
    if not compiler_state.task_spec:
        raise ValueError("Cannot generate alternative prompt without task spec")
    
    # Import here to avoid circular imports
    from app.compiler.generator import generate_alternative_prompt
    
    # Generate alternative prompt
    alternative_prompt = generate_alternative_prompt(compiler_state.task_spec)
    
    return {
        "current_prompt": alternative_prompt,
        "iteration": compiler_state.iteration + 1,  # Increment iteration
        "failure_summary": "Trying alternative prompt generation strategy due to low score",
    }


def refine_prompt_node(state: GraphState) -> GraphState:
    """
    Node 5: Refine the prompt based on reflection.
    
    This node uses the failure analysis to generate an improved prompt.
    Then it increments the iteration counter and loops back.
    """
    compiler_state = convert_state_to_compiler_state(state)
    
    # Generate refined prompt
    refined_prompt = reflector.refine_prompt(compiler_state)
    
    return {
        "current_prompt": refined_prompt,
        "iteration": compiler_state.iteration + 1,
        "failure_summary": None,  # Clear for next iteration
    }


def finalize_node(state: GraphState) -> GraphState:
    """
    Node 6: Finalize the compilation run.
    
    This node sets the completion status and reason.
    It's called when we're done (either success or max iterations).
    """
    compiler_state = convert_state_to_compiler_state(state)
    
    if compiler_state.aggregate_score >= compiler_state.min_score:
        reason = f"Success: Score {compiler_state.aggregate_score:.2%} >= {compiler_state.min_score:.2%}"
    elif compiler_state.iteration >= compiler_state.max_iterations:
        reason = f"Max iterations reached: {compiler_state.iteration}/{compiler_state.max_iterations}"
    else:
        reason = "Unknown completion"
    
    return {
        "is_complete": True,
        "completion_reason": reason,
    }


# ============================================================================
# GRAPH CONSTRUCTION
# ============================================================================

def create_prompt_compiler_graph() -> StateGraph:
    """
    Create and configure the LangGraph workflow.
    
    This function:
    1. Creates a StateGraph
    2. Adds all nodes
    3. Defines edges (connections)
    4. Sets up conditional routing
    
    Returns:
        A compiled graph ready to run
    """
    # Create the graph
    # StateGraph is the main class - it manages the workflow
    workflow = StateGraph(GraphState)
    
    # Add nodes
    # Each node is a function that processes state
    workflow.add_node("generate", generate_prompt_node)
    workflow.add_node("validate", validate_prompt_node)
    workflow.add_node("run_eval", run_and_evaluate_node)
    workflow.add_node("generate_alternative", generate_alternative_prompt_node)  # NEW: Alternative strategy
    workflow.add_node("reflect", reflect_failures_node)
    workflow.add_node("refine", refine_prompt_node)
    workflow.add_node("finalize", finalize_node)
    
    # Define edges (the flow of the graph)
    # START is a special node that represents the beginning
    workflow.add_edge(START, "generate")
    
    # After generate, validate the prompt
    workflow.add_edge("generate", "validate")
    
    # After validation, run the prompt
    workflow.add_edge("validate", "run_eval")
    
    # Conditional routing from run_eval
    # This implements Exercise 2: conditional logic based on score
    # If score < 0.5 and early iteration, try alternative strategy
    workflow.add_conditional_edges(
        "run_eval",  # Route directly from run_eval
        check_score_and_route,  # Function that checks score and returns route
        {
            "done": "finalize",  # If "done", go to finalize
            "try_alternative": "generate_alternative",  # If score < 0.5, try alternative
            "reflect": "reflect",  # Otherwise, continue with normal refinement
        },
    )
    
    # After alternative generation, validate and run again
    workflow.add_edge("generate_alternative", "validate")
    # validate -> run_eval edge already exists
    # The same conditional routing from run_eval will handle it
    # (check_score_and_route will only try alternative once, then route to reflect)
    
    # After reflect, refine the prompt
    workflow.add_edge("reflect", "refine")
    
    # After refine, validate again (prompt might have changed)
    # Then loop back to run_eval
    workflow.add_edge("refine", "validate")
    # validate -> run_eval edge already defined above
    
    # After finalize, we're done
    # END is a special node that represents completion
    workflow.add_edge("finalize", END)
    
    # Compile the graph
    # This validates the graph and makes it ready to run
    return workflow.compile()


def run_compilation(
    task_spec: dict,
    eval_cases: list[dict],
    max_iterations: int = 6,
    min_score: float = 0.90,
) -> CompilerState:
    """
    Run a complete compilation workflow.
    
    This is the main entry point for running the compiler.
    
    Args:
        task_spec: Task specification as dict
        eval_cases: List of eval cases as dicts
        max_iterations: Maximum number of iterations
        min_score: Minimum score threshold
    
    Returns:
        Final CompilerState with results
    """
    # Create the graph
    graph = create_prompt_compiler_graph()
    
    # Initial state
    initial_state: GraphState = {
        "current_prompt": None,
        "iteration": 0,
        "max_iterations": max_iterations,
        "eval_results": [],
        "aggregate_score": 0.0,
        "failure_summary": None,
        "task_spec": task_spec,
        "eval_cases": eval_cases,
        "min_score": min_score,
        "is_complete": False,
        "completion_reason": None,
    }
    
    # Run the graph
    # invoke() runs the graph until it reaches END
    # It returns the final state
    final_state = graph.invoke(initial_state)
    
    # Convert back to CompilerState
    return convert_state_to_compiler_state(final_state)
