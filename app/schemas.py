"""
Core Pydantic schemas for the Prompt Compiler.

This module defines all the data structures used throughout the system.
Pydantic provides automatic validation, type checking, and serialization.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class TaskSpec(BaseModel):
    """
    Defines a task that we want to optimize a prompt for.
    
    This is the "specification" - what we want the LLM to do,
    what constraints it must follow, and what schema the output should match.
    """
    model_config = {"populate_by_name": True}  # Allow both "schema" (alias) and "output_schema"
    
    task_name: str = Field(..., description="Unique identifier for this task")
    description: str = Field(..., description="What the task should accomplish")
    constraints: List[str] = Field(
        default_factory=list,
        description="List of requirements the output must satisfy"
    )
    output_schema: Dict[str, str] = Field(
        default_factory=dict,
        description="Expected output schema (field_name: type)",
        alias="schema"  # Allow "schema" in YAML/JSON, but use output_schema in code
    )


class EvalCase(BaseModel):
    """
    A single test case for evaluating a prompt.
    
    Each case has an input and optional notes about what we expect.
    We'll run the prompt against this input and check if the output
    meets our requirements.
    """
    id: str = Field(..., description="Unique identifier for this test case")
    input: str = Field(..., description="Input text to test the prompt with")
    notes: Optional[str] = Field(
        None,
        description="Optional notes about expected behavior"
    )


class EvalResult(BaseModel):
    """
    Results from evaluating a single case.
    
    Stores the output, whether it passed various checks,
    and a score (0.0 to 1.0).
    """
    case_id: str
    input: str
    output: Optional[str] = None
    raw_output: Optional[str] = None  # Before any parsing
    passed: bool = False
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    errors: List[str] = Field(default_factory=list)
    checks: Dict[str, bool] = Field(
        default_factory=dict,
        description="Individual check results (e.g., 'json_valid': True)"
    )
    # Cost tracking
    tokens_used: Optional[Dict[str, int]] = Field(
        None,
        description="Token usage: {prompt_tokens, completion_tokens, total_tokens}"
    )
    cost: float = Field(default=0.0, ge=0.0, description="Cost for this evaluation in USD")
    # LLM-as-judge scoring (optional)
    judge_score: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="LLM-as-judge quality score (0.0 to 1.0)"
    )
    judge_feedback: Optional[str] = Field(
        None,
        description="Feedback from LLM judge explaining the score"
    )
    judge_tokens: Optional[Dict[str, int]] = Field(
        None,
        description="Token usage for judge evaluation"
    )
    judge_cost: float = Field(default=0.0, ge=0.0, description="Cost for judge evaluation in USD")


class CompilerState(BaseModel):
    """
    The state that flows through the LangGraph workflow.
    
    This is the "memory" of our compilation process. LangGraph will
    pass this state between nodes, and each node can read/modify it.
    
    Key concept: In LangGraph, state is immutable. Nodes return
    partial updates that get merged into the state.
    """
    # Current prompt being tested
    current_prompt: Optional[str] = Field(
        None,
        description="The prompt text we're currently evaluating"
    )
    
    # Iteration tracking
    iteration: int = Field(default=0, ge=0)
    max_iterations: int = Field(default=6, ge=1)
    
    # Evaluation results
    eval_results: List[EvalResult] = Field(default_factory=list)
    aggregate_score: float = Field(default=0.0, ge=0.0, le=1.0)
    
    # Failure analysis
    failure_summary: Optional[str] = Field(
        None,
        description="Summary of what went wrong in the last iteration"
    )
    
    # Task and cases
    task_spec: Optional[TaskSpec] = None
    eval_cases: List[EvalCase] = Field(default_factory=list)
    
    # Configuration
    min_score: float = Field(default=0.90, ge=0.0, le=1.0)
    
    # Status
    is_complete: bool = Field(default=False)
    completion_reason: Optional[str] = Field(
        None,
        description="Why the compilation stopped (success, max_iters, etc.)"
    )
    
    # Cost tracking
    total_tokens: int = Field(default=0, ge=0, description="Total tokens used across all iterations")
    total_cost: float = Field(default=0.0, ge=0.0, description="Total cost in USD")
    iteration_costs: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Cost breakdown per iteration"
    )


class ReflectionResult(BaseModel):
    """
    Result from the reflection step.
    
    The reflector analyzes failures and suggests how to improve the prompt.
    """
    failure_analysis: str = Field(
        ...,
        description="What went wrong and why"
    )
    suggested_changes: List[str] = Field(
        ...,
        description="Specific changes to make to the prompt"
    )
    confidence: float = Field(ge=0.0, le=1.0, description="How confident we are in these suggestions")


class RunArtifact(BaseModel):
    """
    Complete record of a compilation run.
    
    This gets saved to disk so we can inspect what happened.
    """
    run_id: str
    task_name: str
    iterations: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="History of each iteration"
    )
    final_prompt: Optional[str] = None
    final_score: float = 0.0
    completion_reason: str
