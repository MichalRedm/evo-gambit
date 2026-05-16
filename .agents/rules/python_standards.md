# Python Standards

## Version
- Use Python 3.10 or higher.

## Code Style
- Follow PEP 8 (enforced by ruff).
- Use type hints for all function signatures.
- Use `Pydantic` for data validation and settings.

## Documentation
- Use Google-style docstrings.
- Ensure all public classes and methods are documented.

## Testing
- Use `pytest` for all tests.
- Maintain high test coverage for core logic.

## Virtual Environment
- **MANDATORY**: Always use the project's virtual environment (`.venv`) for all operations.
- Never install packages in the global Python environment.
- Use `.venv\Scripts\python` and `.venv\Scripts\pip` (Windows) or `.venv/bin/python` and `.venv/bin/pip` (Unix) to ensure context isolation.

## Observability
- Use `loguru` for all logging. Avoid `print()` or standard `logging` module.
- The logger is pre-configured in `src/evo_gambit/__init__.py`.
