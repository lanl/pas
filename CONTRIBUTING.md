# Contributing to PAS

Thank you for your interest in contributing to PAS (Prelim Attention Score)! This document provides guidelines for contributing.

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/YOUR_USERNAME/PAS.git`
3. Create a feature branch: `git checkout -b feature/your-feature-name`
4. Install dependencies: `poetry install`

## Development Setup

```bash
# Install with dev dependencies
poetry install --with dev

# Set up pre-commit hooks (optional but recommended)
pre-commit install
```

## Code Style

- Follow PEP 8 guidelines
- Use type hints for function signatures
- Write docstrings for public functions and classes
- Keep functions focused and modular

## Pull Request Process

1. Ensure your code passes all existing tests
2. Add tests for new functionality
3. Update documentation if needed
4. Write a clear PR description explaining your changes
5. Link any related issues

## Adding Support for New Models

To add a new VLM:

1. Add model loading logic in `src/pas/utils/model.py`
2. Define prompt templates in `src/pas/constants.py`
3. Handle any special token processing in `src/pas/utils/internal.py`
4. Add tests for the new model
5. Update the README with setup instructions

## Reporting Issues

When reporting bugs, please include:

- Python version and OS
- GPU model and CUDA version
- Full error traceback
- Minimal reproduction steps

## Questions?

Open a GitHub issue for questions or discussion.
