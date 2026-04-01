---
name: python-code-quality
description: 'Ruff + Mypy guidance: run linting, formatting, and static type checking via uv. Use when adding tooling, running local checks, or configuring CI.'
---

# Python Code Quality

A focused skill for running and managing Python code quality tools (Ruff for linting/formatting and Mypy for static type checking) in a `uv`-managed environment. This covers when to use these tools, how to run them locally, manage dependencies, and configure them for CI.

Note that `{project_name}` must be replaced with your actual project package name when following instructions in this skill. For example, if you renamed the package to `my_research_project`, replace `{project_name}` with `my_research_project` in import statements and path references.

## When to Use This Skill

- Use when adding or updating linting/formatting or static type checks.
- Use when configuring developer workflows or CI to enforce code quality.
- Use when troubleshooting lint or type-check failures from CI or local runs.

## Key Files

- [pyproject.toml](pyproject.toml) — central place for `ruff` and `mypy` configuration under `[tool.ruff]`, `[tool.ruff.lint]`, and `[tool.mypy]` (project convention)
- [uv.lock](uv.lock) — locked dependency graph managed by `uv`
- [.python-version](.python-version) — pinned Python version used by `uv`

## Project-specific notes (extracted)

- This project uses `uv` to manage Python versions and dependencies. Use `uv sync` to install dependencies from `uv.lock` into the managed environment.
- Preferred code quality commands in this repo:

```bash
uv run ruff
uv run mypy
```

- Development/code-quality dependencies (e.g., `ruff`, `mypy`) belong in the dev dependency group and should be added with `uv add --dev` so `pyproject.toml` and `uv.lock` are updated and can be committed.

## Step-by-step Workflows

Note that `{project_name}` must be replaced with your actual project package name when following instructions in this skill.

### 1. Sync environment (after cloning or dependency changes)

```bash
uv sync
```

### 2. Local checks

```bash
uv run ruff check src/{project_name}
uv run mypy src/{project_name}
```

### 3. Autoformat / autofix

```bash
uv run ruff format src/{project_name}
uv run ruff check --fix src/{project_name}
```

### 4. Full-repo scan (CI)

```bash
uv sync
uv run ruff check .
uv run mypy src/{project_name}
```

## Configuration

- Prefer placing `ruff` and `mypy` configuration in `pyproject.toml` under `[tool.ruff]`, `[tool.ruff.lint]`, and `[tool.mypy]` for a single source of truth.
- Alternative files are supported (`.ruff.toml`, `mypy.ini`, `setup.cfg`) but `pyproject.toml` is recommended.
- Typical `mypy` settings: `ignore_missing_imports`, `plugins`, and per-module overrides. Configure `ruff` rules and excludes to match project conventions.

## CI Integration

- Ensure CI runs `uv sync` to reproduce the locked environment before executing checks.
- Example CI steps:

```yaml
- run: uv sync
- run: uv run ruff check .
- run: uv run mypy src/{project_name}
```

Note that `{project_name}` must be replaced with your actual project package name when following instructions in this skill.

## Recommendations & Best Practices

- Keep `ruff` and `mypy` as `--dev` dependencies and commit `uv.lock` for reproducible tooling versions.
- Run `uv sync` after changing `pyproject.toml` or the lockfile.
- Consider adding `uv run ruff format` to pre-commit hooks or developer tooling.

## Related files

- `pyproject.toml` — add `[tool.ruff]`, `[tool.ruff.lint]`, and `[tool.mypy]` blocks and declare dev dependencies.

## Troubleshooting

- Missing imports in `mypy`: consider `ignore_missing_imports = True` for third-party packages without stubs, or add stubs/dev dependencies.
- False positives from `ruff`: adjust selected rules or add per-file ignores in `pyproject.toml`.

## References

- `pyproject.toml` for configuration and dev dependency management.
- If desired, I can propose starter `[tool.ruff]`, `[tool.ruff.lint]`, and `[tool.mypy]` snippets or create a CI job example.
