# VSF Frequency Counter - AI Coding Instructions

## Project Overview
Research tool for linguistic analysis that extracts Verb Subcategorization Frames (VSF) from text corpora and generates frequency tables. Built with spaCy for NLP processing and pandas for data manipulation.

## Architecture & Pipeline Flow

The codebase follows a **4-stage pipeline architecture** with abstract base classes and concrete implementations:

1. **Document Loading** → 2. **VSF Construction** → 3. **Frequency Table Making** → 4. **Summarization**

### Key Components

- **DocumentLoader** ([document_loader.py](../src/vsf_freq_counter/pipeline/document_loader.py)): Loads and chunks text files into processable documents
  - `TxtFileDocumentLoader`: Standard text files with sentence cleaning
  - `COCATxtFileDocumentLoader`: COCA corpus with tag handling
  
- **VSFConstructor** ([vsf_constructor.py](../src/vsf_freq_counter/pipeline/vsf_constructor.py)): Core pipeline orchestrating 4 submodules:
  - `Parser`: spaCy-based dependency parsing (uses `en_ud_L1_combined_trf` custom model)
  - `VerbDetector`: Identifies target verbs by xpos tags and dependency filters
  - `VerbDependentTokenIdentifier`: Extracts verb-adjacent tokens
  - `VSFStringConstructor`: Constructs VSF strings (e.g., `"nsubj-v-obj"`)
  
- **VSFFrequencyTableMaker** ([vsf_frequency_table_maker.py](../src/vsf_freq_counter/pipeline/vsf_frequency_table_maker.py)): Aggregates frequencies with pandas
  - Supports min frequency filtering and normalization (per million)
  
- **VSFFrequencyCorpusBuilder** ([vsf_frequency_corpus_builder.py](../src/vsf_freq_counter/vsf_frequency_corpus_builder.py)): Facade pattern combining constructor + frequency table maker

### Two Flavors of VSF Construction

- **RefinedTAASSCVACConstructor**: Replicates TAASSC VAC (Verb-Argument Construction) approach
- **VerbTypeTaggedVSFConstructor**: Alternative rightward token identification strategy

## Development Practices

### Package & Dependency Management

**Use `uv` for all Python operations** (not pip/conda):
```bash
uv sync                    # Install all dependencies
uv sync --no-dev          # Production only (used in Dockerfile)
uv add <package>          # Add runtime dependency
uv add --dev <package>    # Add dev dependency
uv run pytest             # Run commands in managed environment
```

**Custom spaCy Models**: Project uses HuggingFace-hosted custom model:
- `en_ud_L1_combined_trf`: Custom trained dependency parser
- Installed via direct URL in [pyproject.toml](../pyproject.toml#L11)

### Code Quality & Testing

**Linting/Formatting** (configured in [pyproject.toml](../pyproject.toml#L37-L46)):
```bash
uv run ruff check .       # Lint
uv run ruff format .      # Format
```
- Auto-fix on save enabled via `.vscode/settings.json`
- Ruff selects: E, W, F, I, C90 (ignores E203 for black compatibility)
- Line length: 119 characters

**Type Checking**:
```bash
uv run mypy src/
```
- Python 3.11+ required (`pyproject.toml` enforces `>= 3.11`)
- `ignore_missing_imports = true` (spaCy types not comprehensive)

**Testing** (pytest with module-scoped fixtures):
```bash
uv run pytest              # All tests
uv run pytest tests/test_vsf_constructor.py -vv -s  # Single file with verbose output
```
- Tests in [tests/](../tests/) mirror `src/vsf_freq_counter/` structure
- Use `@pytest.fixture(scope="module")` for expensive resources (spaCy models)
- Validation pattern: Check length equality first, then element-wise comparison

### Docker Workflow

**Dockerfile** uses multi-stage pattern with `uv`:
```bash
docker build -t vsf-freq-counter .
docker run --rm -v $(pwd):/app vsf-freq-counter uv run pytest
```
- Base: `python:3.11-slim-trixie` (Debian Trixie for compatibility)
- `uv` binary copied from official image
- GitHub Actions runs tests in Docker (see [.github/workflows/python_tests.yaml](../.github/workflows/python_tests.yaml))

## Conventions & Patterns

### Type Annotations
- Use `Collection[str]` for flexible sequence types (see [type_checker.py](../src/vsf_freq_counter/common/type_checker.py))
- Avoid bare `str` where `Collection[str]` is expected (validated by `validate_collection_of_str`)
- Prefer `list[Token]` over `List[Token]` (modern Python 3.11+ syntax)
- Use `Optional[int]` for nullable parameters with validation (see [value_checker.py](../src/vsf_freq_counter/common/value_checker.py))

### Abstract Base Class Pattern
Every major component uses ABCs with `metaclass=ABCMeta`:
```python
class ComponentName(metaclass=ABCMeta):
    @abstractmethod
    def main_method(self, ...) -> ReturnType:
        raise NotImplementedError
    
    @property
    @abstractmethod
    def key_dependency(self) -> DependencyType:
        raise NotImplementedError
```
Concrete implementations store dependencies as `self._private_attr` with public `@property` getters.

### Validation Helpers
- `validate_collection_of_str(value)`: Type guard for `Collection[str]`
- `validate_all_lengths_same(*args)`: Ensures parallel lists have equal lengths
- `validate_natural_number(value)`: Non-negative integer check

### Naming Conventions
- Pipeline stages: `*Loader`, `*Constructor`, `*Maker`, `*Summarizer`
- Private attributes: `self._attribute` (exposed via `@property`)
- Test fixtures: Match tested component name (e.g., `vsf_constructor` fixture)

## Data Flow & File Structure

**Input**: Text files in `data/raw/` (or COCA format with special tags)
**Output**: Frequency tables in `data/processed/` (CSV with MultiIndex: verb, construction, verb_construction)

**HuggingFace Token**: Required for custom model access
- Store in `environment/huggingface_access_token.json` (gitignored)
- Format: `{"token": "hf_..."}`

## Common Tasks

**Add new VSFConstructor variant**:
1. Create subclass in [vsf_constructor.py](../src/vsf_freq_counter/pipeline/vsf_constructor.py)
2. Implement required properties: `parser`, `verb_detector`, `verb_dependent_token_identifier`, `vsf_string_constructor`
3. Add corresponding `*FrequencyCorpusBuilder` in [vsf_frequency_corpus_builder.py](../src/vsf_freq_counter/vsf_frequency_corpus_builder.py)
4. Write integration test following [test_vsf_constructor.py](../tests/test_vsf_constructor.py) pattern

**Modify VSF string format**:
- Edit subclasses in [vsf_string_constructor.py](../src/vsf_freq_counter/pipeline/vsf_constructor_modules/vsf_string_constructor.py)
- Update tests with new expected patterns (see [test_vsf_string_constructor.py](../tests/test_vsf_string_constructor.py))

**Debug spaCy parsing**:
```python
from vsf_freq_counter.pipeline.vsf_constructor_modules.parser import EnUdL1CombinedTrfParser
parser = EnUdL1CombinedTrfParser()
doc = parser("Your sentence here.")
for token in doc:
    print(token.text, token.dep_, token.head.text, token.pos_, token.tag_)
```
