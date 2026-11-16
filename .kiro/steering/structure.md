# Project Structure

## Organization Philosophy

レイヤードアーキテクチャ + 抽象クラス駆動設計。パイプラインの各ステージは抽象基底クラス（ABCMeta）で定義され、具体クラスが実装を提供する。新しいVSF定義・コーパス形式を追加する際は既存パターンを踏襲して具体クラスを追加する。

## Directory Patterns

### Main Package
**Location**: `src/vsf_freq_counter/`  
**Purpose**: パッケージのルート。`vsf_frequency_corpus_builder.py`がパイプライン全体を統合するファサード  
**Example**: `VSFFrequencyCorpusBuilder`（抽象）→ `RefinedTAASSCVACFrequencyCorpusBuilder` / `VerbTypeTaggedVSFFrequencyCorpusBuilder`（具体）

### Pipeline
**Location**: `src/vsf_freq_counter/pipeline/`  
**Purpose**: 処理ステージごとのモジュール（文書ロード・VSF構築・頻度集計・集約・トークンテーブル構築・エラー訂正）  
**Example**: `document_loader.py`、`vsf_constructor.py`、`vsf_frequency_table_maker.py`、`vsf_frequency_table_summarizer.py`、`verb_construction_token_table_builder.py`（動詞・構文・トークン対応テーブルを構築）、`verb_construction_corrector.py`（エラー訂正パイプライン統合）

### VSF Constructor Modules
**Location**: `src/vsf_freq_counter/pipeline/vsf_constructor_modules/`  
**Purpose**: VSF構築パイプラインの内部コンポーネント（parser・verb_detector・vsf_string_constructor等）  
**Example**: `EnUdL1CombinedTrfParser`（Parser抽象クラスの具体実装）

### Verb Construction Correction Modules
**Location**: `src/vsf_freq_counter/pipeline/verb_construction_correction_modules/`  
**Purpose**: VSF抽出エラーを3段階で検出・訂正するサブパイプライン。`verb_construction_corrector.py`から利用される  
**Pattern**: RuleBasedDetector（ホワイトリスト検証）→ LLMErrorDetector（Ollamaで`is_correct`判定）→ LLMErrorCorrector（Ollamaで`is_fixed`訂正）の順に実行  
**Example**: `WhitelistRuleBasedDetector`、`OllamaLLMErrorDetector`（`OllamaDetectionConfig`）、`OllamaLLMErrorCorrector`（`OllamaCorrectionConfig`）  
**Data flow**: `_build_indexed_columns()` で indexed_token/indexed_sentence_token を生成 → 各ステージ処理 → `_restore_columns()` で tokens/token_ids を復元

### Pipeline Orchestrator
**Location**: `src/vsf_freq_counter/pipeline/multi_file_vsf_processor.py`  
**Purpose**: 全パイプラインステージを統合し、フォルダ内の複数ファイルを一括処理する。`process_folder()`が`(token_table, freq_table)`を返す  
**Example**: `MultiFileVSFProcessor`（抽象）→ `BasicMultiFileVSFProcessor`（具体）  
**Progress pattern**: `process_folder`は`Callable[[int, int, str], None] | None`型のコールバックを受け取り、進捗をGUIへ通知できる

### Common Utilities
**Location**: `src/vsf_freq_counter/common/`  
**Purpose**: 型チェック・値チェック・安全な文字列評価等の横断的ユーティリティ  
**Example**: `type_checker.py`、`value_checker.py`、`eval.py`（`ast.literal_eval`ベースの型安全リスト評価）

### GUI Entry Point
**Location**: `src/notebook.py`  
**Purpose**: marimoノートブックアプリのエントリーポイント。`uv run marimo run src/notebook.py`で起動

### PyInstaller Launcher
**Location**: `src/launcher.py`  
**Purpose**: PyInstaller バンドル環境・開発環境の両方で`notebook.py`を検出して起動するエントリーポイント。`sys.frozen`属性でビルド済みバイナリか否かを判定し、`sys._MEIPASS`（バンドル環境）または`__file__`の親ディレクトリ（開発環境）をベースパスとして使用する  
**Pattern**: `_resolve_base_dir()` → `_resolve_notebook_path()` → `_launch_marimo()` の3段階で起動処理を分離

### Prompts
**Location**: `src/vsf_freq_counter/prompts/`  
**Purpose**: LLMへのシステムプロンプトをMarkdownファイルとして管理し、`load_prompt`でパッケージリソースとして読み込む  
**Example**: `annotation_system_prompt.md`（Claude APIアノテーション用）、`error_detection_system_prompt.md`（Ollamaエラー検出用）、`error_correction_system_prompt.md`（Ollamaエラー訂正用）

### Data Quality Scripts
**Location**: `scripts/`  
**Purpose**: VSF抽出品質保証のためのスタンドアローンスクリプト群。メインパッケージ（`vsf_freq_counter`）とは独立して動作する  
**Pattern**: 番号付きパイプライン（`01_`, `02_`, ...）で順次実行する設計  
**Sub-directories**:
- `scripts/build_llm_dataset/` — データ収集から学習データ作成まで（01〜07）。Claude APIを使ってtoken_tableに`is_correct`/`is_fixed`ラベルを付与
- `scripts/val_eval_dataset_for_llm_cleaning/` — OllamaローカルモデルをCSVバッチで評価し、accuracy/F1をタイムスタンプ付きで`data/processed/val_eval_results/`に保存
- `scripts/evaluate_llm_modules/` — メインパッケージの`verb_construction_correction_modules`を対象にしたLLMモジュール評価スクリプト群（`.sh` + `.py`）

### Tests
**Location**: `tests/`  
**Purpose**: pytest単体テスト。各モジュールに対応するテストファイル  
**Example**: `test_parser.py`、`test_vsf_constructor.py`

### Data
**Location**: `data/`  
**Purpose**: `raw/`（元データ）、`processed/`（加工済み）、`external/`（外部データ）の3層構造  
**Notable sub-dirs**:
- `data/processed/llm_training/` — LLMデータパイプラインの中間成果物（チェックポイント含む）
- `data/processed/val_eval_results/` — LLM評価結果（`{timestamp}_metrics.json` + `{timestamp}_results.csv`形式）

## Naming Conventions

- **ファイル**: `snake_case`（例: `vsf_string_constructor.py`）
- **クラス**: `PascalCase`（例: `RefinedTAASSCVACStringConstructor`）
- **抽象クラス**: 機能を表す名詞（例: `Parser`、`VerbDetector`、`VSFConstructor`）
- **具体クラス**: アルゴリズム名+抽象クラス名（例: `TAASSCLikeVerbDependentTokenIdentifier`）
- **テスト**: `test_{module_name}.py`

## Code Organization Principles

- 抽象クラス（ABCMeta）を先に定義し、同一ファイル内に具体実装を並べる
- `__call__`を`parse`/`detect`等のメソッドのエイリアスとして実装（callable設計）
- インポートは絶対パス（`from vsf_freq_counter.pipeline.xxx import ...`）
- パイプラインの各コンポーネントはプロパティ（`@property`）経由でアクセス

```python
# 典型的な抽象クラス + 具体クラスパターン
class VSFConstructor(metaclass=ABCMeta):
    @abstractmethod
    def construct(self, doc: str) -> tuple[list[Token], list[str|None]]:
        raise NotImplementedError

class RefinedTAASSCVACConstructor(VSFConstructor):
    def construct(self, doc: str) -> tuple[list[Token], list[str|None]]:
        ...  # 具体的な実装
```

---
_Document patterns, not file trees. New files following patterns shouldn't require updates_
