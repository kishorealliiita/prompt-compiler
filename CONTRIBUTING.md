# Contributing to Prompt Compiler

Thank you for your interest in contributing! This document provides guidelines and instructions for contributing.

## How to Contribute

### Reporting Bugs

1. Check if the bug has already been reported in [Issues](https://github.com/kishorealliiita/prompt-compiler/issues)
2. If not, create a new issue with:
   - Clear title and description
   - Steps to reproduce
   - Expected vs actual behavior
   - Environment details (Python version, OS, etc.)

### Suggesting Features

1. Check existing issues and discussions
2. Open a new issue with:
   - Clear description of the feature
   - Use case and motivation
   - Proposed implementation (if you have ideas)

### Code Contributions

1. **Fork the repository**
2. **Create a feature branch**:
   ```bash
   git checkout -b feature/your-feature-name
   ```
3. **Make your changes**:
   - Follow the existing code style
   - Add tests if applicable
   - Update documentation
4. **Test your changes**:
   ```bash
   # Run existing tests
   pytest
   
   # Test your specific feature
   python -m app.main compile --task evals/tasks/incident_summary.yaml --cases evals/cases/incident_summary.json
   ```
5. **Commit your changes**:
   ```bash
   git commit -m "Add feature: description"
   ```
   Use clear, descriptive commit messages.
6. **Push to your fork**:
   ```bash
   git push origin feature/your-feature-name
   ```
7. **Open a Pull Request**:
   - Provide a clear description
   - Reference any related issues
   - Request review from maintainers

## Development Setup

```bash
# Clone your fork
git clone https://github.com/kishorealliiita/prompt-compiler.git
cd prompt-compiler

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -U pip
pip install -r requirements.txt

# Set up pre-commit hooks (if available)
pre-commit install
```

## Code Style

- Follow PEP 8 for Python code
- Use type hints where appropriate
- Keep functions focused and small
- Add docstrings to public functions/classes
- Use meaningful variable names

## Testing

- Add tests for new features
- Ensure existing tests still pass
- Test edge cases and error handling
- Update test cases when changing behavior

## Documentation

- Update README.md if adding features
- Add docstrings to new functions/classes
- Update relevant docs in `docs/` folder
- Include examples in documentation

## Pull Request Guidelines

- Keep PRs focused and small (one feature/fix per PR)
- Provide clear description of changes
- Include tests if applicable
- Update documentation
- Ensure CI checks pass

## Areas for Contribution

### High Priority

- Additional LLM provider support
- More evaluation metrics
- Performance optimizations
- Better error handling

### Medium Priority

- Web UI
- Prompt versioning
- A/B testing features
- Additional examples

### Nice to Have

- Docker support
- CI/CD improvements
- More comprehensive tests
- Documentation improvements

## Questions?

- Open an issue for questions
- Check existing documentation in `docs/`
- Review code comments for implementation details

Thank you for contributing! 🎉
