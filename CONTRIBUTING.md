# Contributing to realtime-rag

Thank you for your interest in contributing!

## Getting Started

1. **Fork** the repository and clone your fork
2. Create a virtual environment and install dev dependencies:
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements-local.txt
   pip install ruff mypy pytest pytest-asyncio pytest-cov
   ```
3. Copy `.env.example` to `.env` and fill in your `OPENAI_API_KEY`
4. Start local infrastructure:
   ```bash
   docker compose -f infra/docker/docker-compose.local.yml up -d
   ```

## Development Workflow

```bash
# Run linter
ruff check .

# Type check
mypy . --ignore-missing-imports

# Run tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=. --cov-report=term-missing
```

## Pull Request Guidelines

- Keep PRs focused — one feature or fix per PR
- Add or update tests for any changed behaviour
- Ensure `ruff` and `mypy` pass before opening a PR
- Write a clear description of what the PR does and why

## Reporting Issues

Please open a GitHub Issue with:
- A clear title
- Steps to reproduce
- Expected vs actual behaviour
- Python version, OS, and relevant dependency versions
