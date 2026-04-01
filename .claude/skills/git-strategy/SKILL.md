---
name: git-strategy
description: 'Git workflow guidance for this repository. Use when adding features, fixing bugs, enhancing analyses, creating branches, writing commit messages, or opening pull requests. Covers GitHub Flow, branch prefix selection, commit message format ([add]/[upd]/[fix] tags), and end-to-end PR workflow from branch creation through merge.'
---

# Git Strategy Skill

A skill for following the git conventions of this repository when implementing any change — from creating a branch to opening a pull request.

## When to Use This Skill

- Adding a new feature, fixing a bug, or enhancing an existing Python module
- Creating or updating an analysis or experiment notebook
- Any other change that requires creating a branch and a PR
- Writing commit messages
- Opening pull requests

## End-to-End Workflow

1. Identify the correct branch **prefix** from the table below
2. Read the matching issue template file (see mapping below) and use its `body` field labels to construct the issue body
3. Create the GitHub issue with `gh issue create`, filling in each field from the template
4. Create branch: `git checkout -b <prefix>/descriptive-name-#<issue-number>`
5. Implement the change
6. Lint and test (for Python changes): `uv run ruff check . && uv run ruff format . && uv run pytest -q`
7. Commit: `git commit -m "[tag] short description"`
8. Push and open a PR to `main`

## Branching Strategy

This repository uses **GitHub Flow** — all work branches off `main` and merges back via PR.

| Prefix | Use case | Linked issue template |
|--------|----------|-----------------------|
| `feat/` | New Python package functionality | Engineering Task |
| `fix/` | Bug fixes | Engineering Task |
| `test/` | Test additions/updates | Engineering Task |
| `analysis/` | Analysis notebooks (`.ipynb`, `.qmd`) | Analysis Task |
| `experiment/` | Experimental notebooks | Analysis Task |
| `data/` | Manual data corrections/cleaning | General Task |
| `doc/` | Documentation changes | General Task |
| `chore/` | Tooling/dependency/environment tasks | General Task |

**Branch naming rule:** `<prefix>/descriptive-name-#<issue-number>`
- Lowercase, hyphen-separated words
- Always append the linked GitHub issue number at the end
- Examples: `feat/pause-detector-#12`, `analysis/filled-pause-rate-#7`, `fix/config-path-#3`

## GitHub Issue Templates

Three issue templates live in `.github/ISSUE_TEMPLATE/`:

| Template | File | Branch prefixes | Workflow |
|----------|------|-----------------|----------|
| Engineering Task | `engineering_task.yml` | `feat/`, `fix/`, `test/` | branch → implement → add/update tests → ensure tests pass → PR |
| Analysis Task | `analysis_task.yml` | `analysis/`, `experiment/` | branch → create notebook (`notebooks/python/*.ipynb` or `notebooks/R/*.qmd`) → PR → summarize results in issue comment |
| General Task | `general_task.yml` | `data/`, `doc/`, `chore/` | branch → implement → PR |

### Issue Template Usage (REQUIRED)

Before creating any issue, you MUST:

1. Read the appropriate template file from `.github/ISSUE_TEMPLATE/` using the Read tool
2. Parse each `label` field under `body` in the YAML
3. Build the `gh issue create --body` content by using those labels as section headers, filling in values based on context

**Branch prefix → template file mapping:**

| Branch prefix | Template file |
|---------------|---------------|
| `feat/`, `fix/`, `test/` | `.github/ISSUE_TEMPLATE/engineering_task.yml` |
| `analysis/`, `experiment/` | `.github/ISSUE_TEMPLATE/analysis_task.yml` |
| `data/`, `doc/`, `chore/` | `.github/ISSUE_TEMPLATE/general_task.yml` |

**Example body construction for Analysis Task** (fields: Objective / Hypothesis, Data Source, Action Steps, Additional Notes):

```
gh issue create \
  --title "[Analysis] ..." \
  --label "Analysis" \
  --body "$(cat <<'EOF'
## Objective / Hypothesis
<fill in>

## Data Source
<fill in>

## Action Steps
- [ ] Create a branch named `analysis/descriptive-name-#<issue>`
- [ ] Create a Python/R notebook
- [ ] Push the branch, open a PR, and review the outcome
- [ ] Summarize the results in a comment on this Issue

## Additional Notes
<fill in or omit>
EOF
)"
```

Always derive field names from the template's `label` values — do not hardcode them.

## Commit Message Format

Use short prefix tags before the description:

| Tag | When to use | Example |
|-----|-------------|---------|
| `[add]` | Adding something new | `[add] pause detector module` |
| `[upd]` | Updating or enhancing existing code/docs | `[upd] revise README with setup steps` |
| `[fix]` | Fixing a bug | `[fix] config path resolution on Windows` |

Format: `[tag] short description` — keep the description concise and in lowercase.

## Constraints

- Do not push directly to `main`; always use a PR
- Do not use `--no-verify` or skip CI checks; fix root causes
- Do not change `uv.lock` or `renv.lock` unless the dependency change is intentional
- CI workflow (`.github/workflows/python_tests.yaml`) is currently disabled — do not re-enable until tests exist
