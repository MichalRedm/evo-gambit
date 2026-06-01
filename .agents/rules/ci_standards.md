# CI Standards

## Linting and Formatting
- Use `ruff` for all Python code.
- Run `ruff check .` to verify compliance.
- Run `ruff format .` to apply formatting.
- Run `ruff format --check .` to verify formatting compliance.

## Pre-Push Requirements
- Ensure all tests pass: `pytest`.
- Ensure `ruff check .` passes.
- Ensure `ruff format --check .` passes.
- Ensure `mypy src tests` passes.

## GitHub Actions
- All PRs and pushes to `main` must pass the `ci.yml` workflow.
- **MANDATORY**: After pushing, use `gh run watch --exit-status` to monitor the remote CI. If it fails, use `gh run view --log` to debug.

## Dependencies and Environment
- Ensure `pytest-asyncio` is installed for async tests.
- When updating `pyproject.toml`, ensure `pip install .` passes.
- Maintain `mistralai < 2.0.0` to avoid `instructor` SDK conflicts.
