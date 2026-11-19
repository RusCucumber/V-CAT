# V-CAT: Verb–Construction Analysis Tool

V-CAT extracts verb–argument constructions from English texts and builds verb–construction frequency tables for
corpus and second language (L2) research.

For each input text, V-CAT:

1. parses sentences with a spaCy dependency parser trained on L1 and L2 English (`en_ud_L1_combined_trf`, Kyle et al.,
   2022);
2. identifies verbs and their dependents and encodes each clause as a construction string (e.g. `nsubj-v-obj`);
3. corrects over-tagged oblique arguments with rule-based detection and a BERT semantic role labeling (SRL) model;
4. aggregates raw and normalized frequencies of verbs, constructions, and verb–construction pairs, and computes the
   ΔP association measure between each verb and construction.

V-CAT can be used as a desktop app (GUI), from the command line, or as a Python library.

## Requirements

- Python 3.11 (other versions are not supported)
- [uv](https://docs.astral.sh/uv/) 0.13 or later (not needed for the Windows app)
- A CUDA-capable GPU is optional. V-CAT runs on the CPU, but processing is considerably slower.

> [!IMPORTANT]
> The parser model `en_ud_L1_combined_trf` is installed from the Hugging Face repository
> [`RusCucumber/en_ud_L1_combined_trf`](https://huggingface.co/RusCucumber/en_ud_L1_combined_trf), which currently
> requires access approval. Installation from source fails with `401 Unauthorized` unless your Hugging Face account
> has been granted access and your credentials are available to uv.

## Installation

### Windows app

Download `v-cat-windows.zip` from the [Releases](https://github.com/RusCucumber/V-CAT/releases) page, extract it, and
run `v-cat.exe` inside the extracted folder. The app opens the V-CAT interface in your web browser.

### From source

```bash
git clone https://github.com/RusCucumber/V-CAT.git
cd V-CAT
uv sync
```

To run the CLI without cloning, use `uvx` with a release tag or commit:

```bash
uvx --python 3.11 --from 'git+https://github.com/RusCucumber/V-CAT@<rev>' vcat --input-dir DIR --output-dir DIR
```

`uvx` / `uv tool` ignore the repository's `uv.lock` and resolve dependencies from the `pyproject.toml` constraints.
For reproducible results, prefer a checkout at a pinned tag with its lockfile (`uv run --project <path-to-checkout>`).

## Usage

### GUI

From a source checkout:

```bash
uv run marimo run src/notebook.py
```

In the app:

1. Set the analysis parameters (**Min Frequency** and **Normalization Unit**).
2. Select one or more `.txt` files and click **Run Analysis**.
3. Explore the frequency table and download it, or the token table, as CSV.
4. Select a verb construction to view its concordance lines.

### Command line

```bash
uv run vcat --input-dir DIR --output-dir DIR [--recursive] [--device auto|cpu|cuda] \
  [--min-frequency N] [--normalization-unit N] [--batch-size N] [--debug]
```

| Option | Description |
|---|---|
| `--input-dir` | Directory containing `.txt` files (extension matched case-insensitively). Required. |
| `--output-dir` | Directory for the output CSV files. Required. |
| `--recursive` | Also process `.txt` files in subdirectories. |
| `--device` | `auto` (default; GPU if CUDA is available), `cpu`, `cuda`, `cuda:N`, or an integer of -1 or greater. |
| `--min-frequency` | Minimum verb–construction frequency to keep (non-negative integer). `0` or omitted applies no filter. |
| `--normalization-unit` | Normalized frequencies are expressed per this many verb–construction tokens. Default: 1,000,000. |
| `--batch-size` | Batch size for the SRL model (positive integer). Default: 32. |
| `--debug` | Re-raise runtime errors and show the traceback. |

Exit codes: `0` on success, `1` on a runtime error or when no `.txt` files are found, and `2` on a usage error
(including a missing input directory).

### Python

```python
from pathlib import Path

from v_cat import run_vcat

token_table, freq_table = run_vcat(sorted(Path("corpus").glob("*.txt")), device="auto")
token_table.to_csv("token_table.csv", index=False)
freq_table.to_csv("freq_table.csv", index=True)
```

## Output

The CLI writes two CSV files to the output directory.

**`token_table.csv`**: one row per extracted verb–construction token.

| Column | Description |
|---|---|
| `verb` | Verb lemma |
| `construction` | Construction string after correction |
| `tokens`, `token_ids` | Tokens that make up the construction (the verb as its lemma) and their positions in the sentence |
| `sentence` | Source sentence |
| `sentence_tokens`, `sentence_token_ids` | Tokenized sentence and token positions |
| `txt_file` | Basename of the source file |

**`freq_table.csv`**: one row per verb–construction pair, indexed by `verb`, `construction`, and `verb_construction`.

| Column | Description |
|---|---|
| `verb_frequency`, `construction_frequency`, `verb_construction_frequency` | Raw frequencies |
| `normalized_verb_frequency`, `normalized_construction_frequency`, `normalized_verb_construction_frequency` | Frequencies normalized per `--normalization-unit` verb–construction tokens |
| `delta_p` | ΔP: P(construction \| verb) − P(construction \| other verbs) |

> [!NOTE]
> ΔP is computed from the full frequency table. When `--min-frequency` is greater than 0, the filtered rows are
> excluded from the totals, so ΔP values may be inaccurate.

## Models

| Model | Purpose | Source |
|---|---|---|
| `en_ud_L1_combined_trf` | POS tagging and dependency parsing | Kyle et al. (2022), trained with [LCR-ADS-Lab/l2-nlp-training-spacy](https://github.com/LCR-ADS-Lab/l2-nlp-training-spacy); installed as a package dependency |
| `dannashao/bert-base-uncased-finetuned-advanced-srl_arg` | Semantic role labeling for argument correction | [Hugging Face](https://huggingface.co/dannashao/bert-base-uncased-finetuned-advanced-srl_arg); downloaded to the Hugging Face cache on first run |

## Citation

If you use V-CAT in your research, please cite the following article. The full metadata is in
[`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button in the sidebar).

> Matsuura, R., & Murao, R. Beyond single words and fixed phrases: Developing a verb-construction analysis tool and
> frequency list.

Please also cite the parser model:

> Kyle, K., Eguchi, M., Miller, A., & Sither, T. (2022). A dependency treebank of spoken second language English. In
> *Proceedings of the 17th Workshop on Innovative Use of NLP for Building Educational Applications (BEA 2022)*
> (pp. 39–45). Association for Computational Linguistics. https://doi.org/10.18653/v1/2022.bea-1.7

## Acknowledgements

This work was supported by JSPS KAKENHI Grant Number 24K00085.

## Development

```bash
uv sync
uv run ruff check src tests
uv run pytest
```

Evaluation scripts and data pipelines used in the V-CAT paper are kept in a separate repository,
[RusCucumber/v-cat-evaluation](https://github.com/RusCucumber/v-cat-evaluation) (private).
