# CI Standards

## Linting and Formatting
- Use `ruff` for all Python code.
- Run `ruff check .` to verify compliance.
- Run `ruff format .` to apply formatting.

## Pre-Push Requirements
- Ensure all tests pass: `pytest`.
- Ensure ruff check passes.

## GitHub Actions
- All PRs and pushes to `main` must pass the `ci.yml` workflow.
