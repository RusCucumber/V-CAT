<div align="center">

<img src="assets/v-cat_logo.png" alt="V-CAT: Verb–Construction Analysis Tool" width="360">

<p><strong>Extract verb–argument constructions from English texts and build verb–construction frequency lists</strong><br>
for corpus linguistics and second language (L2) research.</p>

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-managed-DE5FE9?logo=uv&logoColor=white)
[![Model on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Model-en__ud__trf__l1-FFD21E)](https://huggingface.co/RusCucumber/en_ud_trf_l1)
[![Code license: CC BY-NC-SA 4.0](https://img.shields.io/badge/code-CC%20BY--NC--SA%204.0-lightgrey)](LICENSE)
[![Model license: CC BY-NC-SA 4.0](https://img.shields.io/badge/model-CC%20BY--NC--SA%204.0-lightgrey)](https://huggingface.co/RusCucumber/en_ud_trf_l1)

[Installation](#installation) · [Usage](#usage) · [Output](#output) · [Models](#models) · [Citation](#citation) · [License](#license)

</div>

---

## Overview

V-CAT turns raw `.txt` files into a verb–construction frequency list. For each input text, it:

1. 🧩 **Parses** sentences with the transformer-based spaCy parser
   [`en_ud_trf_l1`](https://huggingface.co/RusCucumber/en_ud_trf_l1), trained on the Universal Dependencies treebanks
   used by Kyle & Eguchi (2024).
2. 🔎 **Identifies** verbs and their dependents and encodes each clause as a construction string (e.g. `nsubj-v-obj`).
3. 🛠️ **Corrects** over-tagged oblique arguments with rule-based detection and a BERT semantic role labeling (SRL) model.
4. 📊 **Counts** raw and normalized frequencies of verbs, constructions, and verb–construction pairs, and computes the
   ΔP association measure between each verb and construction.

```mermaid
flowchart LR
    A[".txt files"] --> B["Parse<br/>en_ud_trf_l1"]
    B --> C["Verbs + dependents<br/>→ construction strings"]
    C --> D["Correct obliques<br/>rules + SRL"]
    D --> E["token_table.csv<br/>freq_table.csv"]
```

V-CAT runs as a **desktop app** (GUI), from the **command line**, or as a **Python library**.

## Requirements

- Python 3.11 (other versions are not supported)
- [uv](https://docs.astral.sh/uv/) 0.13 or later (not needed for the Windows and macOS apps)
- A CUDA-capable GPU is optional. V-CAT runs on the CPU, but processing is considerably slower.

## Installation

> [!TIP]
> **Quick start from source:** `git clone https://github.com/RusCucumber/V-CAT.git && cd V-CAT && uv sync`, then
> `uv run marimo run src/notebook.py` to open the app.

### Windows app

Download `v-cat-windows.zip` from the [Releases](https://github.com/RusCucumber/V-CAT/releases) page, extract it, and
run `v-cat.exe` inside the extracted folder. The app opens the V-CAT interface in your web browser.

### macOS app (Apple Silicon)

Download `v-cat-macos-arm64.zip` from the [Releases](https://github.com/RusCucumber/V-CAT/releases) page and extract
it. Then run the `v-cat` executable inside the extracted `v-cat` folder, either by double-clicking it in Finder or from
a terminal:

```bash
./v-cat/v-cat
```

The app opens the V-CAT interface in your web browser (default: http://localhost:2718). To quit, close the terminal
window or press `Ctrl+C`.

> [!WARNING]
> The macOS app runs only on Apple Silicon (M1 or later) Macs, and it is not notarized by Apple. If macOS blocks it
> ("cannot be opened because the developer cannot be verified"), remove the quarantine attribute from the extracted
> folder and run it again:
>
> ```bash
> xattr -dr com.apple.quarantine v-cat
> ```
>
> Alternatively, allow it under **System Settings → Privacy & Security**. On Intel Macs, install from source instead.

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

<details>
<summary><strong>All options</strong></summary>

| Option                 | Description                                                                                           |
| ---------------------- | ----------------------------------------------------------------------------------------------------- |
| `--input-dir`          | Directory containing `.txt` files (extension matched case-insensitively). Required.                   |
| `--output-dir`         | Directory for the output CSV files. Required.                                                         |
| `--recursive`          | Also process `.txt` files in subdirectories.                                                          |
| `--device`             | `auto` (default; GPU if CUDA is available), `cpu`, `cuda`, `cuda:N`, or an integer of -1 or greater.  |
| `--min-frequency`      | Minimum verb–construction frequency to keep (non-negative integer). `0` or omitted applies no filter. |
| `--normalization-unit` | Normalized frequencies are expressed per this many verb–construction tokens. Default: 1,000,000.      |
| `--batch-size`         | Batch size for the SRL model (positive integer). Default: 32.                                         |
| `--debug`              | Re-raise runtime errors and show the traceback.                                                       |

</details>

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

| Column                                  | Description                                                                                      |
| --------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `verb`                                  | Verb lemma                                                                                       |
| `construction`                          | Construction string after correction                                                             |
| `tokens`, `token_ids`                   | Tokens that make up the construction (the verb as its lemma) and their positions in the sentence |
| `sentence`                              | Source sentence                                                                                  |
| `sentence_tokens`, `sentence_token_ids` | Tokenized sentence and token positions                                                           |
| `txt_file`                              | Basename of the source file                                                                      |

**`freq_table.csv`**: one row per verb–construction pair, indexed by `verb`, `construction`, and `verb_construction`.

| Column                                                                                                     | Description                                                                |
| ---------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| `verb_frequency`, `construction_frequency`, `verb_construction_frequency`                                  | Raw frequencies                                                            |
| `normalized_verb_frequency`, `normalized_construction_frequency`, `normalized_verb_construction_frequency` | Frequencies normalized per `--normalization-unit` verb–construction tokens |
| `delta_p`                                                                                                  | ΔP: P(construction \| verb) − P(construction \| other verbs)               |

> [!NOTE]
> ΔP is computed from the full frequency table. When `--min-frequency` is greater than 0, the filtered rows are
> excluded from the totals, so ΔP values may be inaccurate.

## Models

| Model                                                    | Purpose                                        | Source                                                                                                                                                                  |
| -------------------------------------------------------- | ---------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `en_ud_trf_l1`                                           | POS tagging (PTB) and dependency parsing (UD)  | [Hugging Face](https://huggingface.co/RusCucumber/en_ud_trf_l1); training data follow Kyle & Eguchi (2024) (see [License](#license)); installed as a package dependency |
| `dannashao/bert-base-uncased-finetuned-advanced-srl_arg` | Semantic role labeling for argument correction | [Hugging Face](https://huggingface.co/dannashao/bert-base-uncased-finetuned-advanced-srl_arg); downloaded to the Hugging Face cache on first run                        |

## Citation

If you use V-CAT in your research, please cite the following article. The full metadata is in
[`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button in the sidebar).

> Matsuura, R., & Murao, R. (in press). Beyond single words and fixed phrases: Developing a verb–construction analysis
> tool and frequency list. _Research Methods in Applied Linguistics_.

<details>
<summary>BibTeX</summary>

```bibtex
@article{matsuura_beyond_inpress,
  author  = {Matsuura, Ryuki and Murao, Remi},
  title   = {Beyond Single Words and Fixed Phrases: Developing a Verb--Construction Analysis Tool and Frequency List},
  journal = {Research Methods in Applied Linguistics},
  note    = {In press}
}
```

</details>

The training data of the parser model follow:

> Kyle, K., & Eguchi, M. (2024). Evaluating NLP models with written and spoken L2 samples. _Research Methods in Applied
> Linguistics_, _3_(2), 100120. https://doi.org/10.1016/j.rmal.2024.100120

## Acknowledgements

This work was supported by JSPS KAKENHI Grant Number 24K00085.

## License

V-CAT is licensed under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](LICENSE)
(CC BY-NC-SA 4.0). You may use, share, and adapt it for non-commercial purposes with attribution, and adaptations must
be distributed under the same license. Commercial use requires permission from the authors; please contact
Ryuki Matsuura (rmatsuur\[at\]andrew.cmu.edu).

The parser model [`en_ud_trf_l1`](https://huggingface.co/RusCucumber/en_ud_trf_l1) is also distributed under
CC BY-NC-SA 4.0. It is fine-tuned from
[`roberta-base`](https://huggingface.co/roberta-base) (MIT) on the following Universal Dependencies treebanks, following
the training data of Kyle & Eguchi (2024):

<details>
<summary>Training treebanks and their licenses</summary>

| Treebank                                                                            | License         |
| ----------------------------------------------------------------------------------- | --------------- |
| [UD_English-EWT](https://github.com/UniversalDependencies/UD_English-EWT)           | CC BY-SA 4.0    |
| [UD_English-GUM](https://github.com/UniversalDependencies/UD_English-GUM)           | CC BY-NC-SA 4.0 |
| [UD_English-PUD](https://github.com/UniversalDependencies/UD_English-PUD)           | CC BY-SA 3.0    |
| [UD_English-Pronouns](https://github.com/UniversalDependencies/UD_English-Pronouns) | CC BY-SA 4.0    |

</details>

Third-party packages installed as dependencies, or bundled in the Windows and macOS apps, remain under their own licenses.

## Development

```bash
uv sync
uv run ruff check src tests
uv run pytest
```

Evaluation scripts and data pipelines used in the V-CAT paper are kept in a separate repository,
[RusCucumber/v-cat-evaluation](https://github.com/RusCucumber/v-cat-evaluation).
