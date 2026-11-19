# Research Project Template

This repository is a research project template using R and Python.

Evaluation scripts and data pipelines live in a separate repository:
[RusCucumber/v-cat-evaluation](https://github.com/RusCucumber/v-cat-evaluation) (private).

## Headless CLI / library usage

Only Python 3.11 is supported. `uv.lock` is generated with a recent uv (0.13 or later).

Run the same extraction, correction, and frequency pipeline as the marimo notebook without starting the GUI:

```bash
uv run vcat --input-dir DIR --output-dir DIR [--device auto|cpu|cuda] [--recursive] [--min-frequency N] [--normalization-unit N] [--batch-size N]
```

Square brackets mark optional arguments. By default, `.txt` files directly under the input directory are processed
(the extension is matched case-insensitively); `--recursive` also includes subdirectories. `--device` accepts `auto`,
`cpu`, `cuda`, `cuda:N`, or an integer of -1 or greater. The default `auto` uses the GPU when CUDA is available and the
CPU otherwise. `--batch-size` and `--normalization-unit` take positive integers, and `--min-frequency` takes a
non-negative integer. With `--min-frequency 0` or when it is omitted, no frequency filter is applied.
`--debug` re-raises runtime errors and shows the traceback.

Exit codes: `0` for success, `1` for a runtime error or when no `.txt` files are found, and `2` for a usage error
(including a missing input directory).

The output directory receives `token_table.csv` and `freq_table.csv`. The token table includes `txt_file`, the source
file's basename.

Use the shared pipeline from Python:

```python
from pathlib import Path

from vsf_freq_counter import run_vcat

token_table, freq_table = run_vcat(sorted(Path("corpus").glob("*.txt")), device="auto")
token_table.to_csv("token_table.csv", index=False)
freq_table.to_csv("freq_table.csv", index=True)
```

Run from another project with either a Git revision or a local checkout:

```bash
uvx --python 3.11 --from 'git+https://github.com/RusCucumber/V-CAT@<rev>' vcat --input-dir DIR --output-dir DIR
uv run --project <path-to-checkout> vcat --input-dir DIR --output-dir DIR
```

Replace `<rev>` with a commit or tag and `<path-to-checkout>` with the checkout path. `uvx` / `uv tool` ignore the
repository's `uv.lock` and resolve dependencies from `pyproject.toml` constraints. For reproducibility, prefer
`uv run --project` with a checkout at a pinned commit and its matching lockfile.

The `en_ud_L1_combined_trf` model wheel is hosted on Hugging Face and installed as a package dependency. The BERT SRL
model `dannashao/bert-base-uncased-finetuned-advanced-srl_arg` is downloaded to the Hugging Face cache on first run.
Both model locations are independent of the current working directory.

# How to Start?

## 1. rye
```{bash}
rye init .
rye sync
```

## 2. Ruff
1. Run following scripts

```{bash}
rye add --dev ruff
rye sync
```

2. Modify .vscode/settings.json
```{json}
{
    "[python]": {
        "editor.codeActionsOnSave": {
            "source.fixAll.ruff": "explicit",
            "source.organizeImports.ruff": "explicit"
        }
    },
    "python.analysis.extraPaths": [
        "./src/PROJECT_NAME"
    ]
}
```

3. Commit change

## 3. R
1. Set renv
```{R}
renv::init()
```

2. Install pacman
```{r}
install.packages("pacman")
```

3. Snapshot installed packages
```{r}
renv::snapshot()
```
