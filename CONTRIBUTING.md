# Contributing to ChurnSense AI

Thank you for your interest in contributing to ChurnSense AI! This document outlines the process for contributing to the repository.

## Development Setup

1. **Fork and clone** the repository.
2. **Create a virtual environment**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```
3. **Install dependencies using Make**:
   ```bash
   make install
   ```
   *This automatically installs the requirements and configures the `pre-commit` hooks.*

## Coding Style & Linting

We maintain a strict quality bar. All code must be linted and formatted before being merged.

- We use **Ruff** for linting.
- We use **Black** for formatting (line length 88).
- We use **Pyright** for strict static type checking.

You can run all checks locally using:
```bash
make lint
make format
```

Your commits will also be automatically checked by `pre-commit`.

## Branch Naming Conventions

Please use the following prefixes for your branches:
- `feature/` - for new features (e.g., `feature/add-docker`)
- `fix/` - for bug fixes (e.g., `fix/api-latency`)
- `docs/` - for documentation updates
- `refactor/` - for code refactoring

## Pull Request Workflow

1. Create a feature branch from `main`.
2. Ensure you have added or updated tests in the `tests/` directory.
3. Run `make test` to ensure coverage remains >90%.
4. Push your branch and open a Pull Request against `main`.
5. Ensure all CI checks pass (if applicable) and await review from maintainers.
