# Prompt Compiler

> Automatically generate, test, and refine prompts using evaluation-driven optimization with LangGraph

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![CI](https://github.com/kishorealliiita/prompt-compiler/actions/workflows/ci.yml/badge.svg)](https://github.com/kishorealliiita/prompt-compiler/actions/workflows/ci.yml)

**Prompt Compiler** treats prompts like code: versioned, tested, scored, and improved with feedback. Instead of "prompting by vibes", this tool uses an automated evaluation loop to systematically optimize prompts until they meet your quality threshold.

## ✨ Features

- 🤖 **Automated Prompt Generation**: LLM generates initial prompts from task specifications
- 🧪 **Deterministic Evaluation**: Reproducible scoring based on JSON validity, field presence, types, and constraints
- 🎯 **LLM-as-Judge**: Optional quality scoring beyond structural correctness
- 🔄 **Iterative Refinement**: Automatic prompt improvement based on failure analysis
- 📊 **Cost Tracking**: Monitor token usage and costs per iteration
- 📝 **Artifact Management**: Save and inspect complete run history
- 🎓 **Learning-Focused**: Built to teach LangChain and LangGraph concepts

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/kishorealliiita/prompt-compiler.git
cd prompt-compiler

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -U pip
pip install -r requirements.txt
```

### Configuration

```bash
# Set your OpenAI API key
export OPENAI_API_KEY="your-api-key-here"

# Optional: Set model (defaults to gpt-4o-mini)
export LLM_MODEL="gpt-4o-mini"
```

### Run Your First Compilation

```bash
python -m app.main compile \
  --task evals/tasks/incident_summary.yaml \
  --cases evals/cases/incident_summary.json \
  --max-iters 6 \
  --min-score 0.90 \
  --out outputs/runs
```

## 📖 How It Works

The Prompt Compiler uses a LangGraph workflow to optimize prompts:

```
Generate → Validate → Run & Evaluate → [Check Score]
                                        ├─ score >= threshold → Done ✅
                                        └─ Otherwise → Reflect → Refine → Loop
```

1. **Generate**: Creates an initial prompt from task specification
2. **Validate**: Checks prompt structure and length
3. **Run & Evaluate**: Tests prompt against all eval cases with deterministic scoring
4. **Reflect**: LLM analyzes failures and suggests improvements
5. **Refine**: Generates improved prompt based on reflection
6. **Loop**: Repeats until threshold met or max iterations reached

### Evaluation Methods

**Deterministic Scoring** (always enabled):
- ✅ JSON validity (handles markdown code fences)
- ✅ Required fields present
- ✅ Type checking
- ✅ Constraint satisfaction

**LLM-as-Judge** (optional):
- Assesses quality on: task completion, accuracy, completeness, clarity, usefulness
- Provides actionable feedback
- Combines with deterministic score (configurable weights)

## 📁 Project Structure

```
prompt-compiler/
├── app/
│   ├── main.py              # CLI entrypoint
│   ├── schemas.py           # Pydantic data models
│   ├── llm.py              # LangChain LLM wrapper
│   ├── cost_tracker.py     # Token usage and cost tracking
│   ├── prompts/            # Prompt templates
│   ├── compiler/           # Core compilation components
│   │   ├── generator.py    # Prompt generation
│   │   ├── runner.py       # Execute prompts on cases
│   │   ├── evaluator.py    # Deterministic scoring
│   │   ├── llm_judge.py    # LLM-as-judge scoring
│   │   ├── reflector.py    # Failure analysis
│   │   └── artifacts.py    # Save run artifacts
│   └── graph/
│       └── prompt_graph.py # LangGraph workflow
├── evals/
│   ├── tasks/              # Task specifications (YAML)
│   └── cases/              # Evaluation cases (JSON)
├── outputs/
│   └── runs/               # Run artifacts
├── docs/                   # Documentation
└── README.md
```

## 📝 Task Specifications

Define your task in YAML:

```yaml
task_name: incident_summary
description: >
  Summarize incident logs into a concise JSON object for on-call handoff.
constraints:
  - Output MUST be valid JSON (no markdown)
  - Output MUST include fields: root_cause, impact, next_actions, confidence
  - confidence MUST be a float between 0 and 1
schema:
  root_cause: string
  impact: string
  next_actions: array[string]
  confidence: float
```

## 🧪 Evaluation Cases

Define test cases in JSON:

```json
[
  {
    "id": "case_001",
    "input": "Service checkout started timing out after deploy 1.2.7. 5xx increased to 12%. DB connections saturated.",
    "notes": "Should identify DB connection saturation + deploy correlation."
  }
]
```

## ⚙️ Configuration

### Environment Variables

```bash
# Required
export OPENAI_API_KEY="your-key"

# Optional
export LLM_MODEL="gpt-4o-mini"              # Model for prompt generation/execution
export JUDGE_MODEL="gpt-4o-mini"            # Model for LLM-as-judge
export USE_LLM_JUDGE="false"                # Enable LLM-as-judge (true/false)
export EVAL_DETERMINISTIC_WEIGHT="0.7"      # Weight for deterministic score (0.0-1.0)
```

### CLI Options

```bash
python -m app.main compile \
  --task <path>           # Task specification YAML
  --cases <path>          # Evaluation cases JSON
  --max-iters <int>       # Maximum iterations (default: 6)
  --min-score <float>     # Minimum score threshold (default: 0.90)
  --out <path>            # Output directory (default: outputs/runs)
```

## 📊 Outputs

Each compilation run creates a directory with:

```
outputs/runs/run_20240101_120000/
├── state.json          # Complete state snapshot
├── final_prompt.txt    # The optimized prompt
├── report.md           # Human-readable report with scores and costs
└── iterations/         # Per-iteration details
    ├── iteration_1/
    │   ├── prompt.txt
    │   ├── results.json
    │   └── reflection.txt
    └── ...
```

## 🎓 Learning Resources

This project demonstrates LangChain and LangGraph concepts:

- **[Architecture](docs/ARCHITECTURE.md)**: System design and components

### Key Concepts Covered

**LangChain:**
- ChatModel interface
- Message types (System, Human, Assistant)
- Prompt templates
- Structured outputs with Pydantic

**LangGraph:**
- StateGraph and state management
- Nodes and edges
- Conditional routing
- Iterative workflows

## 🔧 Advanced Features

### LLM-as-Judge

Enable quality scoring beyond structure:

```bash
export USE_LLM_JUDGE=true
export EVAL_DETERMINISTIC_WEIGHT=0.7  # 70% deterministic, 30% judge
```

### Cost Tracking

Costs are automatically tracked per iteration and displayed in reports:
- Token usage (input, output, total)
- Cost per case
- Cost per iteration
- Total compilation cost

### Streaming

Enable streaming for better UX during prompt execution:

```python
# In runner.py, set stream=True
results = runner.run_prompt_on_cases(..., stream=True, show_progress=True)
```

## 🛠️ Development

### Setup Development Environment

```bash
# Install dependencies
pip install -r requirements.txt

# Run tests (if available)
pytest

# Run linter
ruff check .
```

### CI/CD

This project uses GitHub Actions for continuous integration:

- **Linting**: Runs `ruff` to check code quality
- **Formatting**: Checks code formatting with `black`
- **Testing**: Runs `pytest` on Python 3.9, 3.10, and 3.11
- **Coverage**: Generates test coverage reports

The CI workflow runs automatically on:
- Push to `main`, `master`, or `develop` branches
- Pull requests to `main`, `master`, or `develop` branches

To run CI checks locally:
```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run linting
ruff check .

# Check formatting
black --check .

# Run tests with coverage
pytest --cov=app --cov-report=term-missing
```

### Project Structure

- **`app/`**: Main application code
- **`evals/`**: Task specifications and test cases
- **`docs/`**: Documentation and guides
- **`outputs/`**: Generated run artifacts (gitignored)

## 🤝 Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

**Repository:** [https://github.com/kishorealliiita/prompt-compiler](https://github.com/kishorealliiita/prompt-compiler)

### Quick Contribution Guide

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Add tests if applicable
5. Update documentation
6. Commit your changes (`git commit -m 'Add amazing feature'`)
7. Push to the branch (`git push origin feature/amazing-feature`)
8. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Built with [LangChain](https://github.com/langchain-ai/langchain) and [LangGraph](https://github.com/langchain-ai/langgraph)
- Inspired by the need for systematic prompt engineering

## 📚 Additional Resources

- [LangChain Documentation](https://python.langchain.com/)
- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [Pydantic Documentation](https://docs.pydantic.dev/)

## 🐛 Troubleshooting

### Common Issues

**"OPENAI_API_KEY not set"**
```bash
export OPENAI_API_KEY="your-key"
```

**Import Errors**
```bash
# Make sure you're in the project root
pip install -r requirements.txt
```

**Graph Compilation Errors**
- Check that all nodes are properly connected
- Verify state schema matches node return types

## 📈 Roadmap

- [ ] Add more evaluation metrics
- [ ] Support for additional LLM providers
- [ ] Web UI for visualization
- [ ] Prompt versioning and diffing
- [ ] Integration with prompt management platforms

## 💬 Support

- Open an issue for bug reports or feature requests
- Check [docs/](docs/) for detailed guides
- Review [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines

---

**Happy Prompt Engineering! 🚀**
