# Research Project Template

This repository is a research project template using R and Python.

## Headless CLI / library usage

サポートする Python は 3.11 のみです。`uv.lock` は新しい uv（0.13 以降）で生成されています。

Run the same extraction, correction, and frequency pipeline as the marimo notebook without starting the GUI:

```bash
uv run vcat --input-dir DIR --output-dir DIR [--device auto|cpu|cuda] [--recursive] [--min-frequency N] [--normalization-unit N] [--batch-size N]
```

角括弧は省略可能な引数を表します。既定では入力ディレクトリ直下の `.txt` ファイルを拡張子の大文字・小文字を区別せず処理し、
`--recursive` でサブディレクトリも対象にします。`--device` は `auto`、`cpu`、`cuda`、`cuda:N`、
または -1 以上の整数を受け付けます。既定値の `auto` は CUDA が利用可能なら GPU、それ以外は CPU を使います。
`--batch-size` と `--normalization-unit` は正の整数、`--min-frequency` は 0 以上の整数を指定します。
`--min-frequency 0` または省略時は頻度フィルターを適用しません。
`--debug` を指定すると実行時エラーを再送出し、トレースバックを表示します。

終了コード: `0` は成功、`1` は実行時エラーまたは `.txt` ファイルなし、`2` は使用方法の誤り（入力ディレクトリが存在しない場合を含む）です。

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
