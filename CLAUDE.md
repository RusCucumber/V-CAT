# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Research tool for linguistic analysis that extracts Verb Subcategorization Frames (VSF) from text corpora and generates frequency tables. Uses spaCy (with a custom HuggingFace-hosted dependency parser) for NLP and pandas for data manipulation.

## Commands

All commands use `uv` — never use pip or conda directly.

```bash
# Dependencies
uv sync                    # Install all dependencies
uv add <package>           # Add runtime dependency
uv add --dev <package>     # Add dev dependency

# Testing
uv run pytest              # All tests
uv run pytest tests/test_vsf_constructor.py -vv -s  # Single file, verbose

# Code quality
uv run ruff check .        # Lint
uv run ruff format .       # Format
uv run mypy src/           # Type checking
```

Ruff: line length 119, selects E/W/F/I/C90, ignores E203.

## Architecture

**4-stage pipeline** with abstract base classes and concrete implementations:

```
DocumentLoader → VSFConstructor → VSFFrequencyTableMaker → VSFFrequencyCorpusBuilder (facade)
```

### Pipeline stages

1. **DocumentLoader** (`pipeline/document_loader.py`): Loads and chunks text into processable strings. Two variants: `TxtFileDocumentLoader` (standard text) and `COCATxtFileDocumentLoader` (COCA corpus format with tag stripping).

2. **VSFConstructor** (`pipeline/vsf_constructor.py`): Orchestrates 4 submodules sequentially:
   - `Parser` — spaCy-based dependency parsing using `en_ud_L1_combined_trf` custom model (loaded with lemmatizer from `en_core_web_sm` due to gap in custom model)
   - `VerbDetector` — Filters tokens by xpos tags, dependency relations, and target lemma list
   - `VerbDependentTokenIdentifier` — Extracts verb-adjacent tokens (left+right or rightward-only depending on variant)
   - `VSFStringConstructor` — Constructs VSF strings like `"nsubj-v-obj"`

   Two construction flavors:
   - **RefinedTAASSCVACConstructor**: TAASSC VAC approach (bidirectional token extraction)
   - **VerbTypeTaggedVSFConstructor**: Alternative rightward-only extraction strategy

3. **VSFFrequencyTableMaker** (`pipeline/vsf_frequency_table_maker.py`): Pandas aggregation. Output DataFrame has MultiIndex columns: `verb_frequency`, `construction_frequency`, `verb_construction_frequency`, plus normalized-per-million variants.

4. **VSFFrequencyCorpusBuilder** (`vsf_frequency_corpus_builder.py`): Facade combining constructor + frequency maker into a single `create_vsf_frequency_corpus(doc: str) -> pd.DataFrame` call.

### Conventions

**ABC pattern** — Every major component uses `metaclass=ABCMeta`. Private attributes as `self._attr` exposed via `@property`.

**Type annotations** — Use `Collection[str]` (not bare `str`) for flexible sequences. Modern Python 3.11+ syntax (`list[Token]` not `List[Token]`).

**Validation helpers** in `common/`:
- `validate_collection_of_str(value)` — rejects bare strings, validates all elements
- `validate_all_lengths_same(*args)` — ensures parallel lists are equal length
- `validate_natural_number(value)` — validates positive integers

**Test fixtures** — Use `@pytest.fixture(scope="module")` for expensive spaCy models. Validation pattern: check length equality first, then element-wise comparison.

**Naming** — Pipeline stages: `*Loader`, `*Constructor`, `*Maker`, `*Summarizer`. Test fixtures match the component name being tested.

### Data

- **Input**: Text files in `data/raw/` (gitignored)
- **Output**: Frequency tables in `data/processed/` (CSV)
- **HuggingFace token**: Required for custom model — store in `environment/huggingface_access_token.json` as `{"token": "hf_..."}` (gitignored)

### Adding a new VSFConstructor variant

1. Subclass `VSFConstructor` in `pipeline/vsf_constructor.py`, implementing properties: `parser`, `verb_detector`, `verb_dependent_token_identifier`, `vsf_string_constructor`
2. Add a corresponding `*FrequencyCorpusBuilder` in `vsf_frequency_corpus_builder.py`
3. Write an integration test following `tests/test_vsf_constructor.py`
