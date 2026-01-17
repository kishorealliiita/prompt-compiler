# Learning Guide: LangChain & LangGraph

This guide walks you through the codebase to understand LangChain and LangGraph concepts.

## 🎯 Learning Path

### Phase 1: LangChain Basics (30 min)

**Start here:** `app/llm.py`

This file teaches you:
1. **ChatModel Interface**: How LangChain abstracts different LLM providers
2. **Message Types**: SystemMessage, HumanMessage, AIMessage
3. **Invocation**: How to call LLMs with `invoke()` and `stream()`

**Key Concepts:**
```python
# LangChain provides a unified interface
llm = ChatOpenAI(model_name="gpt-4o-mini")

# Messages are structured
messages = [
    SystemMessage(content="You are a helpful assistant"),
    HumanMessage(content="What is 2+2?"),
]

# Invoke returns an AIMessage
response = llm.invoke(messages)
print(response.content)  # "4"
```

**Try it:**
- Modify `get_llm()` to support multiple providers
- Experiment with different temperatures
- Try streaming responses

---

### Phase 2: Data Models (20 min)

**Read:** `app/schemas.py`

This file teaches you:
1. **Pydantic Models**: Type-safe data structures
2. **Validation**: Automatic input validation
3. **Serialization**: Converting to/from JSON

**Key Concepts:**
```python
# Pydantic provides validation
class TaskSpec(BaseModel):
    task_name: str
    description: str
    constraints: List[str]

# Automatic validation
spec = TaskSpec(
    task_name="test",
    description="Do something",
    constraints=["Must be JSON"]
)

# Serialization
spec_dict = spec.model_dump()
spec_json = spec.model_dump_json()
```

**Try it:**
- Add a new field to `TaskSpec`
- Create a new schema for a different use case
- Experiment with field validators

---

### Phase 3: LangGraph Fundamentals (45 min)

**Study:** `app/graph/prompt_graph.py`

This is the most important file for learning LangGraph!

#### 3.1 State Definition (10 min)

**Lines 28-60:** `GraphState` TypedDict

Learn:
- How to define state structure
- Using `Annotated` for list reducers
- State immutability

**Key Concepts:**
```python
class GraphState(TypedDict):
    current_prompt: str | None
    iteration: int
    eval_results: Annotated[list, reducer]  # Needs reducer!
```

**Try it:**
- Add a new field to state
- Create a custom reducer function

#### 3.2 Nodes (15 min)

**Lines 80-180:** Node functions

Learn:
- Nodes are just Python functions
- They receive full state
- They return partial updates

**Key Concepts:**
```python
def my_node(state: GraphState) -> GraphState:
    # Read from state
    value = state["some_field"]
    
    # Do work
    new_value = process(value)
    
    # Return partial update
    return {"some_field": new_value}
```

**Try it:**
- Add a new node that logs progress
- Create a node that validates state
- Experiment with different update patterns

#### 3.3 Graph Construction (20 min)

**Lines 200-280:** `create_prompt_compiler_graph()`

Learn:
- Creating a `StateGraph`
- Adding nodes
- Defining edges
- Conditional routing

**Key Concepts:**
```python
# Create graph
workflow = StateGraph(GraphState)

# Add nodes
workflow.add_node("name", function)

# Simple edges
workflow.add_edge("node1", "node2")

# Conditional edges (decision points!)
workflow.add_conditional_edges(
    "check",
    decision_function,  # Returns "path1" or "path2"
    {
        "path1": "node_a",
        "path2": "node_b",
    },
)

# Compile
graph = workflow.compile()

# Run
final_state = graph.invoke(initial_state)
```

**Try it:**
- Add a new node to the graph
- Create a new conditional branch
- Experiment with different routing logic

---

### Phase 4: Putting It Together (30 min)

**Explore:** `app/compiler/`

See how all the pieces fit together:

1. **generator.py**: Uses LangChain to generate prompts
2. **runner.py**: Executes prompts on test cases
3. **evaluator.py**: Scores outputs deterministically
4. **reflector.py**: Uses LLM to analyze failures
5. **artifacts.py**: Saves run history

**Try it:**
- Add a new evaluation check
- Modify the reflection prompt
- Add logging to track progress

---

### Phase 5: Running & Debugging (20 min)

**Run:** The CLI

```bash
python -m app.main compile \
  --task evals/tasks/incident_summary.yaml \
  --cases evals/cases/incident_summary.json
```

**Debug:**
- Check `outputs/runs/` for artifacts
- Read `report.md` to see what happened
- Inspect `state.json` for full state

**Try it:**
- Create your own task spec
- Add more eval cases
- Experiment with different parameters

---

## 🧪 Exercises

### Exercise 1: Add a New Node ✅ COMPLETE
Add a "validate" node that checks if the prompt is too long before running.

**See `EXERCISE_1_VALIDATE_NODE.md` for the complete implementation!**

The validate node:
- Checks prompt length (warns if > 8000 chars)
- Validates minimum content
- Runs after `generate` and after `refine`
- Demonstrates how to add nodes to LangGraph workflows

### Exercise 2: Add Conditional Logic ✅ COMPLETE
Add a branch that tries a different prompt generation strategy if score < 0.5.

**See `EXERCISE_2_CONDITIONAL_ROUTING.md` for the complete implementation!**

The conditional routing:
- Checks score after first evaluation
- Routes to alternative generation if score < 0.5
- Uses different strategy (more structured, example-driven)
- Demonstrates state-based conditional routing in LangGraph

### Exercise 3: Add Streaming ✅ COMPLETE
Modify the runner to stream LLM responses and show progress.

**See `EXERCISE_3_STREAMING.md` for the complete implementation!**

The streaming implementation:
- Uses LangChain's `llm.stream()` for incremental tokens
- Shows real-time progress with Rich library
- Optional feature (maintains backward compatibility)
- Demonstrates streaming concepts in LangChain

### Exercise 4: Add Cost Tracking ✅ COMPLETE
Track token usage and cost for each iteration.

**See `EXERCISE_4_COST_TRACKING.md` for the complete implementation!**

The cost tracking system:
- Extracts token usage from LangChain responses
- Calculates costs based on model pricing
- Tracks costs per iteration and total
- Displays costs in CLI and artifacts

### Exercise 5: Add LLM-as-Judge ✅ COMPLETE
Create an evaluator that uses an LLM to score outputs based on quality.

**See `EXERCISE_5_LLM_JUDGE.md` for the complete implementation!**

The LLM-as-judge system:
- Uses an LLM to evaluate output quality beyond structure
- Combines deterministic and quality scores (weighted average)
- Provides actionable feedback for improvements
- Can be enabled/disabled via `USE_LLM_JUDGE` environment variable
- Tracks judge costs separately

---

## 📚 Additional Resources

### LangChain Documentation
- [LangChain Docs](https://python.langchain.com/)
- [Chat Models](https://python.langchain.com/docs/modules/model_io/chat/)
- [Prompt Templates](https://python.langchain.com/docs/modules/model_io/prompts/)

### LangGraph Documentation
- [LangGraph Docs](https://langchain-ai.github.io/langgraph/)
- [State Management](https://langchain-ai.github.io/langgraph/concepts/low_level/#state)
- [Conditional Edges](https://langchain-ai.github.io/langgraph/concepts/low_level/#conditional-edges)

### Pydantic Documentation
- [Pydantic Docs](https://docs.pydantic.dev/)
- [Models](https://docs.pydantic.dev/latest/concepts/models/)
- [Validation](https://docs.pydantic.dev/latest/concepts/validators/)

---

## 💡 Tips for Learning

1. **Read the code comments** - They explain concepts inline
2. **Run the code** - See it in action
3. **Modify and experiment** - Break things, fix them, learn
4. **Check the outputs** - Inspect what the system produces
5. **Add print statements** - See state changes in real-time
6. **Read the LangGraph docs** - Deep dive into concepts

---

## 🎓 Key Takeaways

### LangChain
- Provides unified interface for LLMs
- Uses message-based API
- Supports streaming and async
- Easy to swap providers

### LangGraph
- State flows through graph
- Nodes are functions that process state
- Edges define flow
- Conditional routing enables decision-making
- Loops are just edges back to previous nodes

### Best Practices
- Use Pydantic for type safety
- Keep nodes focused and testable
- Make state structure clear
- Document your graph flow
- Save artifacts for debugging

---

Happy Learning! 🚀
