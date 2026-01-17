# Architecture

This document describes the architecture and design decisions of the Prompt Compiler.

## Overview

The Prompt Compiler is built using **LangGraph** to orchestrate an iterative workflow that generates, tests, and refines prompts until they meet quality thresholds.

## Core Components

### 1. LangGraph Workflow (`app/graph/prompt_graph.py`)

The workflow is the heart of the system, orchestrating all components:

```
START → Generate → Validate → Run & Evaluate → [Check Score]
                                                  ├─ score >= min → Finalize → END
                                                  ├─ score < 0.5 (iter 1) → Generate Alternative
                                                  └─ Otherwise → Reflect → Refine → Validate → Loop
```

**Key Concepts:**
- **StateGraph**: Defines the workflow structure
- **Nodes**: Functions that process state (generate, validate, evaluate, reflect, refine)
- **Edges**: Connections between nodes (can be conditional)
- **State**: TypedDict that flows through the graph (immutable updates)

### 2. Compiler Components (`app/compiler/`)

#### Generator (`generator.py`)
- Creates initial prompt from task specification
- Uses meta-prompting (LLM generates prompt for another LLM)
- Supports alternative generation strategies

#### Runner (`runner.py`)
- Executes prompts against evaluation cases
- Supports streaming for better UX
- Tracks token usage and costs

#### Evaluator (`evaluator.py`)
- Deterministic scoring: JSON validity, fields, types, constraints
- Optional LLM-as-judge integration
- Combines scores using weighted average

#### LLM Judge (`llm_judge.py`)
- Uses LLM to assess output quality
- Scores on: task completion, accuracy, completeness, clarity, usefulness
- Provides actionable feedback

#### Reflector (`reflector.py`)
- Analyzes evaluation failures
- Identifies specific issues
- Suggests prompt improvements

#### Artifacts (`artifacts.py`)
- Saves complete run history
- Generates human-readable reports
- Includes cost summaries

### 3. Data Models (`app/schemas.py`)

All data structures use **Pydantic** for:
- Type safety
- Automatic validation
- Easy serialization/deserialization

**Key Models:**
- `TaskSpec`: Task definition (description, constraints, schema)
- `EvalCase`: Test case (input, notes)
- `EvalResult`: Evaluation result (output, score, errors, costs)
- `CompilerState`: Workflow state (prompt, iteration, results, scores)

### 4. LLM Wrapper (`app/llm.py`)

Abstracts LangChain's ChatModel interface:
- Unified interface for different providers
- Handles message construction
- Extracts token usage
- Supports streaming

### 5. Cost Tracker (`app/cost_tracker.py`)

Tracks token usage and costs:
- Model pricing database
- Token extraction from responses
- Cost calculation
- Cost formatting

## State Management

LangGraph uses **immutable state updates**:

```python
class GraphState(TypedDict):
    current_prompt: str | None
    iteration: int
    eval_results: Annotated[list, reducer]
    aggregate_score: float
    # ...
```

**Key Points:**
- Nodes receive full state
- Nodes return partial updates (only changed fields)
- LangGraph merges updates automatically
- Lists need reducers to specify merge behavior

## Evaluation Flow

1. **Deterministic Checks** (always):
   - JSON parsing (handles markdown fences)
   - Field presence validation
   - Type checking
   - Constraint satisfaction

2. **LLM-as-Judge** (optional):
   - Quality assessment beyond structure
   - Provides feedback
   - Combined with deterministic score

3. **Score Aggregation**:
   - Average of individual case scores
   - Weighted combination if judge enabled

## Design Decisions

### Why LangGraph?

- **Explicit Control Flow**: Graph structure makes workflow clear
- **State Management**: Built-in state handling reduces boilerplate
- **Conditional Routing**: Easy decision-making based on state
- **Iterative Loops**: Natural support for refinement loops

### Why Pydantic?

- **Type Safety**: Catch errors early
- **Validation**: Automatic data validation
- **Serialization**: Easy JSON conversion
- **Documentation**: Self-documenting models

### Why Deterministic + LLM Scoring?

- **Reproducibility**: Deterministic checks are stable
- **Quality**: LLM judge assesses beyond structure
- **Flexibility**: Can use either or both
- **Cost Control**: Deterministic is free, judge is optional

## Extension Points

### Add New Evaluator

1. Add check function to `evaluator.py`
2. Integrate into `evaluate_result()`
3. Update score calculation

### Add New Provider

1. Update `app/llm.py` to support new provider
2. Add pricing to `cost_tracker.py`
3. Test with existing workflows

### Add New Node

1. Create node function in `prompt_graph.py`
2. Add to workflow graph
3. Connect with edges
4. Update state schema if needed

## Performance Considerations

- **Caching**: Consider caching LLM responses for same inputs
- **Parallelization**: Could parallelize case evaluation
- **Streaming**: Use streaming for better perceived latency
- **Cost Optimization**: Use cheaper models for judge/reflection

## Security Considerations

- **API Keys**: Never commit API keys
- **Input Validation**: All inputs validated via Pydantic
- **Output Sanitization**: Consider sanitizing outputs before saving

## Future Improvements

- **Multi-model Support**: Compile with different models
- **Prompt Versioning**: Track prompt evolution
- **A/B Testing**: Compare prompt variants
- **Human-in-the-Loop**: Allow human feedback
- **Web UI**: Visualize compilation process
