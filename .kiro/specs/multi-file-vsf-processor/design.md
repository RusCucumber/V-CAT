# Design Document: multi-file-vsf-processor

## Overview

`MultiFileVSFProcessor` は、VSF Freq Counter パイプラインに新たに追加するフォルダ単位のオーケストレーション層である。入力フォルダ内のすべての `.txt` ファイルを一括処理し、コンコーダンス用トークンテーブル（`token_table`）と集約済み頻度テーブル（`freq_table`）の2つの `pd.DataFrame` を返す。

**Purpose**: 研究者が複数ファイルからなるコーパスを一括処理できるようにし、GUI アプリ（marimo）から単一のメソッド呼び出しで頻度表とコンコーダンス表を取得できる基盤を提供する。  
**Users**: SLA 研究者および英語教育教材開発者が、marimo UI を通じてフォルダを指定してコーパスを処理するワークフローで利用する。  
**Impact**: 既存の `pipeline/` コンポーネントに変更を加えず、新ファイル `multi_file_vsf_processor.py` と `pipeline/__init__.py` の更新のみで完結する。

### Goals

- 既存の5つのパイプラインコンポーネントをオーケストレーションし、フォルダ単位の一括処理を実現する
- 抽象クラス（`MultiFileVSFProcessor`）と具体クラス（`BasicMultiFileVSFProcessor`）の2層構造でプロジェクトの設計方針に準拠する
- GUI から呼び出し可能な進捗コールバックインターフェースを提供する

### Non-Goals

- `pipeline/` 既存クラスの変更・リファクタリング
- COCA 形式など `.txt` 以外のファイル形式のサポート（`COCATxtFileDocumentLoader` 対応は別要件）
- 非同期処理・並列処理（単一スレッドの逐次処理のみ）
- marimo UI コンポーネント自体の実装（`notebook.py` は別スコープ）

---

## Requirements Traceability

| Requirement | Summary | Components | Interfaces | Flows |
|-------------|---------|------------|------------|-------|
| 1.1 | ABCMeta で抽象クラス定義 | `MultiFileVSFProcessor` | — | — |
| 1.2 | `process_folder` シグネチャ宣言 | `MultiFileVSFProcessor` | `process_folder` | — |
| 1.3 | 5依存を `@property @abstractmethod` で宣言 | `MultiFileVSFProcessor` | 5 abstract properties | — |
| 1.4 | 同一ファイルに抽象→具体の順で配置 | `multi_file_vsf_processor.py` | — | — |
| 2.1 | `__init__` で5依存を抽象型で受け取る | `BasicMultiFileVSFProcessor` | `__init__` | — |
| 2.2 | 抽象プロパティを実装 | `BasicMultiFileVSFProcessor` | 5 properties | — |
| 2.3 | `.txt` ファイル一覧取得 | `BasicMultiFileVSFProcessor` | `process_folder` | Folder Scan |
| 2.4 | `load_document()` 呼び出し | `BasicMultiFileVSFProcessor` | `process_folder` | File Processing Loop |
| 2.5 | Token 有効期間内に文字列変換 | `BasicMultiFileVSFProcessor` | `process_folder` | Doc Chunk Loop |
| 2.6 | per-doc 頻度テーブル生成 | `BasicMultiFileVSFProcessor` | `process_folder` | Doc Chunk Loop |
| 2.7 | concat + summarize で結合 | `BasicMultiFileVSFProcessor` | `process_folder` | Aggregation |
| 2.8 | `(token_table, freq_table)` を返す | `BasicMultiFileVSFProcessor` | `process_folder` | — |
| 3.1 | `progress_callback` パラメータ | `BasicMultiFileVSFProcessor` | `process_folder` | File Processing Loop |
| 3.2 | ファイル完了後にコールバック呼び出し | `BasicMultiFileVSFProcessor` | `process_folder` | File Processing Loop |
| 3.3 | `None` 時はコールバック呼び出しなし | `BasicMultiFileVSFProcessor` | `process_folder` | — |
| 4.1 | 存在しないパスで `FileNotFoundError` | `BasicMultiFileVSFProcessor` | `process_folder` | Error Path |
| 4.2 | `.txt` ゼロ件で `FileNotFoundError` | `BasicMultiFileVSFProcessor` | `process_folder` | Error Path |
| 4.3 | `str | Path` を内部で `Path` に変換 | `BasicMultiFileVSFProcessor` | `process_folder` | — |
| 4.4 | ファイルパス指定時に `NotADirectoryError` | `BasicMultiFileVSFProcessor` | `process_folder` | Error Path |
| 4.5 | 動詞ゼロ処理結果に `ValueError` | `BasicMultiFileVSFProcessor` | `process_folder` | Error Path |
| 5.1–5.5 | テストファイルと検証内容 | `test_multi_file_vsf_processor.py` | — | — |

---

## Architecture

### Existing Architecture Analysis

`pipeline/` 層は文書ロード → VSF 構築 → 頻度集計 → 集約 → トークンテーブル構築の5ステージで構成されている。各ステージは `ABCMeta` 抽象クラス + 具体クラスの2層構造を持ち、同一ファイル内に抽象→具体の順で定義される。

`vsf_frequency_corpus_builder.py` は単一 doc 文字列を処理するファサードとして存在するが、フォルダ単位・マルチファイル処理の責務は持たず、TODO コメントが複数残るリファクタリング対象ファイルである。今回の実装は `pipeline/` 内に新モジュールとして追加することで、既存ファサードへの影響を避ける。

### Architecture Pattern & Boundary Map

```mermaid
graph TB
    subgraph Pipeline Layer
        MFP[MultiFileVSFProcessor\nabstract]
        BMFP[BasicMultiFileVSFProcessor\nconcrete]
        DL[DocumentLoader]
        VSFC[VSFConstructor]
        VCTB[VerbConstructionTokenTableBuilder]
        VFTM[VSFFrequencyTableMaker]
        VFTS[VSFFrequencyTableSummarizer]
    end

    subgraph Output
        TT[token_table\npd.DataFrame]
        FT[freq_table\npd.DataFrame]
    end

    subgraph Caller
        GUI[notebook.py\nmarimo UI]
    end

    GUI -->|process_folder| BMFP
    BMFP -->|implements| MFP
    BMFP -->|load_document| DL
    BMFP -->|construct| VSFC
    BMFP -->|build_verb_construction_token_table| VCTB
    BMFP -->|make_vsf_frequency_table| VFTM
    BMFP -->|summarize_vsf_frequency_table| VFTS
    BMFP --> TT
    BMFP --> FT
```

**Architecture Integration**:
- Selected pattern: Orchestrator（既存コンポーネントを依存注入で受け取り、処理順序を制御するオーケストレーター）
- Domain boundaries: `pipeline/` 層内に留まり、GUI 層（`notebook.py`）から呼ばれる
- Existing patterns preserved: ABCMeta 2層構造、`@property @abstractmethod`、依存注入、絶対インポート
- New components rationale: フォルダ単位のオーケストレーションは既存コンポーネントの責務外であり、新ファイルとして独立させる
- Steering compliance: `structure.md` の「ABCMeta を先に定義、同一ファイル内に具体実装」「抽象クラス駆動設計」に準拠

### Technology Stack

| Layer | Choice / Version | Role in Feature | Notes |
|-------|------------------|-----------------|-------|
| Language | Python 3.11.9 | 実装言語 | `.python-version` でピン留め済み |
| Data Processing | pandas 2.3+ | DataFrame 操作（concat, 返り値） | 既存依存 |
| NLP | spaCy 3.5.x | Token オブジェクト（construct の返り値） | 既存依存 |
| Standard Library | pathlib.Path | フォルダスキャン・パス操作 | 新規依存なし |
| Standard Library | collections.abc.Callable | progress_callback 型注釈 | 新規依存なし |

---

## System Flows

### フォルダ処理フロー（主系）

```mermaid
sequenceDiagram
    participant Caller
    participant BMFP as BasicMultiFileVSFProcessor
    participant DL as DocumentLoader
    participant VSFC as VSFConstructor
    participant VCTB as VerbConstructionTokenTableBuilder
    participant VFTM as VSFFrequencyTableMaker
    participant VFTS as VSFFrequencyTableSummarizer

    Caller->>BMFP: process_folder(folder_path, progress_callback)
    BMFP->>BMFP: Path(folder_path).glob("*.txt")
    loop per .txt file
        BMFP->>DL: load_document(txt_path)
        DL-->>BMFP: list[str] doc_list
        loop per doc chunk
            BMFP->>VSFC: construct(doc)
            VSFC-->>BMFP: verb_list, vsf_result_list
            Note over BMFP: Token lifetime: 同イテレーション内で即座に文字列化
            BMFP->>VCTB: build_verb_construction_token_table(verb_list, vsf_string, vsf_tokens)
            VCTB-->>BMFP: token_df
            BMFP->>VFTM: make_vsf_frequency_table(verb_list, vsf_string)
            VFTM-->>BMFP: freq_df
        end
        BMFP->>Caller: progress_callback(i+1, total, filename) [if not None]
    end
    BMFP->>BMFP: pd.concat(token_dfs, ignore_index=True) → token_table
    Note over BMFP: token_table.empty == True なら ValueError
    BMFP->>VFTS: summarize_vsf_frequency_table(freq_dfs)
    VFTS-->>BMFP: freq_table
    BMFP-->>Caller: (token_table, freq_table)
```

**Key decisions**:
- `construct()` → `build_verb_construction_token_table()` を同一ループイテレーション内で呼ぶことが Token ライフタイム保証の不変条件（詳細は `research.md` の「Token ライフタイム問題」参照）
- `progress_callback` はファイル処理完了後（doc チャンクループ終了後）に呼び出す（`current_index` は 1-origin）

### エラーパス

```mermaid
flowchart TB
    A[process_folder 呼び出し] --> B{folder_path 存在?}
    B -- No --> E1[FileNotFoundError\npath が見つからない旨のメッセージ]
    B -- Yes --> B2{folder_path はディレクトリ?}
    B2 -- No --> E3[NotADirectoryError\nディレクトリでない旨のメッセージ]
    B2 -- Yes --> C{.txt ファイルが1件以上?}
    C -- No --> E2[FileNotFoundError\n.txt が見つからない旨のメッセージ]
    C -- Yes --> D[ファイル処理ループへ]
    D --> F[全ファイル処理完了]
    F --> H[pd.concat(token_dfs, ignore_index=True)]
    H --> G{token_table が空(行ゼロ)?}
    G -- Yes --> E4[ValueError\n動詞が検出されなかった旨のメッセージ]
    G -- No --> S[summarize_vsf_frequency_table]
    S --> I[tuple を返す]
```

---

## Components and Interfaces

### Summary

| Component | Layer | Intent | Req Coverage | Key Dependencies | Contracts |
|-----------|-------|--------|--------------|-----------------|-----------|
| `MultiFileVSFProcessor` | Pipeline 抽象 | フォルダ処理の抽象インターフェース定義 | 1.1–1.4 | — | Service |
| `BasicMultiFileVSFProcessor` | Pipeline 具体 | フォルダ内 `.txt` の一括処理とオーケストレーション | 2.1–2.8, 3.1–3.3, 4.1–4.3 | 5 pipeline components (P0) | Service |

---

### Pipeline 抽象層

#### `MultiFileVSFProcessor`

| Field | Detail |
|-------|--------|
| Intent | フォルダ単位処理の抽象インターフェース。将来的な処理アルゴリズム差し替えを可能にする |
| Requirements | 1.1, 1.2, 1.3, 1.4 |

**Responsibilities & Constraints**
- `ABCMeta` を metaclass とし、`process_folder` と5つの依存プロパティを `@abstractmethod` として宣言する
- 具体的な処理アルゴリズムを持たない（インターフェース定義のみ）
- 同一ファイル内で `BasicMultiFileVSFProcessor` より前に定義する

**Contracts**: Service [✓]

##### Service Interface

```python
from abc import ABCMeta, abstractmethod
from pathlib import Path
from collections.abc import Callable

import pandas as pd

from vsf_freq_counter.pipeline.document_loader import DocumentLoader
from vsf_freq_counter.pipeline.vsf_constructor import VSFConstructor
from vsf_freq_counter.pipeline.verb_construction_token_table_builder import VerbConstructionTokenTableBuilder
from vsf_freq_counter.pipeline.vsf_frequency_table_maker import VSFFrequencyTableMaker
from vsf_freq_counter.pipeline.vsf_frequency_table_summarizer import VSFFrequencyTableSummarizer


class MultiFileVSFProcessor(metaclass=ABCMeta):

    @property
    @abstractmethod
    def document_loader(self) -> DocumentLoader: ...

    @property
    @abstractmethod
    def vsf_constructor(self) -> VSFConstructor: ...

    @property
    @abstractmethod
    def token_table_builder(self) -> VerbConstructionTokenTableBuilder: ...

    @property
    @abstractmethod
    def freq_table_maker(self) -> VSFFrequencyTableMaker: ...

    @property
    @abstractmethod
    def freq_table_summarizer(self) -> VSFFrequencyTableSummarizer: ...

    @abstractmethod
    def process_folder(
        self,
        folder_path: str | Path,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]: ...
```

- Preconditions: なし（引数バリデーションは具体クラスが担う）
- Postconditions: `(token_table, freq_table)` の tuple を返す
- Invariants: `process_folder` の第1要素は token_table、第2要素は freq_table

---

### Pipeline 具体層

#### `BasicMultiFileVSFProcessor`

| Field | Detail |
|-------|--------|
| Intent | `MultiFileVSFProcessor` の具体実装。フォルダ内 `.txt` を逐次処理し、token_table と freq_table を生成して返す |
| Requirements | 2.1–2.8, 3.1–3.3, 4.1–4.3 |

**Responsibilities & Constraints**
- `MultiFileVSFProcessor` を継承し、すべての抽象メソッド・プロパティを実装する
- `__init__` で受け取った依存をプライベート属性（`self._document_loader` 等）に保持し、`@property` で公開する
- `process_folder` はフォルダのバリデーション → `.txt` 一覧取得 → ファイルループ → doc チャンクループ → concat/summarize の順で処理する
- **不変条件**: `construct()` の呼び出し直後（同一 for イテレーション内）に `build_verb_construction_token_table()` を呼ぶこと（Token ライフタイム保証）

**Dependencies**
- Inbound: `notebook.py`（marimo UI） — `process_folder` を呼び出す（P1）
- Outbound: `DocumentLoader` — ファイルをチャンクリストに変換（P0）
- Outbound: `VSFConstructor` — doc 文字列から verb_list と vsf_result_list を生成（P0）
- Outbound: `VerbConstructionTokenTableBuilder` — トークンテーブル行を生成（P0）
- Outbound: `VSFFrequencyTableMaker` — per-doc 頻度テーブルを生成（P0）
- Outbound: `VSFFrequencyTableSummarizer` — 全 doc 頻度テーブルを集約（P0）

**Contracts**: Service [✓]

##### Service Interface

```python
class BasicMultiFileVSFProcessor(MultiFileVSFProcessor):

    def __init__(
        self,
        document_loader: DocumentLoader,
        vsf_constructor: VSFConstructor,
        token_table_builder: VerbConstructionTokenTableBuilder,
        freq_table_maker: VSFFrequencyTableMaker,
        freq_table_summarizer: VSFFrequencyTableSummarizer,
    ) -> None: ...

    # --- Abstract property implementations ---

    @property
    def document_loader(self) -> DocumentLoader: ...

    @property
    def vsf_constructor(self) -> VSFConstructor: ...

    @property
    def token_table_builder(self) -> VerbConstructionTokenTableBuilder: ...

    @property
    def freq_table_maker(self) -> VSFFrequencyTableMaker: ...

    @property
    def freq_table_summarizer(self) -> VSFFrequencyTableSummarizer: ...

    # --- Core method ---

    def process_folder(
        self,
        folder_path: str | Path,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Returns:
            token_table (pd.DataFrame): コンコーダンス用詳細テーブル
                columns: verb, construction, tokens, token_ids,
                         sentence, sentence_tokens, sentence_token_ids
            freq_table (pd.DataFrame): 集約済み頻度テーブル
                index:   verb, construction, verb_construction
                columns: verb_frequency, construction_frequency,
                         verb_construction_frequency,
                         normalized_verb_frequency,
                         normalized_construction_frequency,
                         normalized_verb_construction_frequency
        Raises:
            FileNotFoundError: folder_path が存在しない場合
            FileNotFoundError: folder_path 内に .txt ファイルが存在しない場合
        """
        ...
```

- Preconditions: `folder_path` は `str` または `pathlib.Path` で指定できる
- Postconditions: token_table は `ignore_index=True` で concat された flat DataFrame、freq_table は `summarize_vsf_frequency_table` の出力（MultiIndex 付き）
- Invariants: `progress_callback` が呼ばれる回数は `.txt` ファイルの件数と等しい

**Implementation Notes**
- Integration: `vsf_result_list` からの変換は `vsf_string = [item[0] for item in vsf_result_list]`、`vsf_tokens = [item[1] for item in vsf_result_list]` で行う（`vsf_frequency_corpus_builder.py` の既存パターンに倣う）
- Validation: `Path(folder_path).exists()` で存在確認 → `folder.is_dir()` でディレクトリ確認（`NotADirectoryError`）→ `list(folder.glob("*.txt"))` が空リストの場合に `FileNotFoundError` を raise する → 全処理後 `pd.concat(token_dfs, ignore_index=True)` を実行し、結果の DataFrame が空（`.empty == True`）の場合に `ValueError` を raise する（`summarize_vsf_frequency_table` 呼び出しより前）
- Risks: Token ライフタイム違反は実行時エラーとして検出が困難。`construct()` と `build_verb_construction_token_table()` の呼び出しを必ず同一イテレーション内に保つこと（コードコメントで明示する）

---

## Data Models

### Domain Model

本機能は新たなドメインエンティティを導入しない。入力フォルダ内の `.txt` ファイルを処理単位とし、処理結果を既存の DataFrame スキーマで返す。

### Logical Data Model

#### `token_table` スキーマ

| Column | Type | Description |
|--------|------|-------------|
| verb | str | 動詞の原形（lemma） |
| construction | str | VSF 文字列（例: `nsubj-v-obj`） |
| tokens | str | 構成トークンの repr（例: `['eat', 'rice']`） |
| token_ids | str | トークンの doc 内インデックスの repr |
| sentence | str | 動詞が含まれる文の文字列 |
| sentence_tokens | str | 文内全トークンの repr |
| sentence_token_ids | str | 文内全トークンのインデックスの repr |

`ignore_index=True` で concat するため、index は単純な連番整数になる。

#### `freq_table` スキーマ

| Level / Column | Type | Description |
|----------------|------|-------------|
| (index) verb | str | 動詞の原形 |
| (index) construction | str | VSF 文字列 |
| (index) verb_construction | str | `{verb}_{construction}` |
| verb_frequency | int | コーパス全体での動詞出現頻度 |
| construction_frequency | int | コーパス全体での構造出現頻度 |
| verb_construction_frequency | int | コーパス全体での動詞+構造の共起頻度 |
| normalized_verb_frequency | float | 正規化済み動詞頻度 |
| normalized_construction_frequency | float | 正規化済み構造頻度 |
| normalized_verb_construction_frequency | float | 正規化済み共起頻度 |

`BasicVSFFrequencyTableSummarizer.summarize_vsf_frequency_table()` の出力スキーマに依存する。

---

## Error Handling

### Error Strategy

「Fail Fast」原則に従い、`process_folder` の冒頭でフォルダの存在と `.txt` ファイルの存在を検証し、問題があれば即座に例外を raise する。内部ループでの例外は上位に伝播させる（握り潰さない）。

### Error Categories and Responses

| 条件 | 例外クラス | メッセージ例 |
|------|-----------|------------|
| `folder_path` が存在しない | `FileNotFoundError` | `"Folder not found: {folder_path}"` |
| `folder_path` がディレクトリでない | `NotADirectoryError` | `"Not a directory: {folder_path}"` |
| `.txt` ファイルが0件 | `FileNotFoundError` | `"No .txt files found in: {folder_path}"` |
| 処理後 `token_dfs` が空（動詞ゼロ） | `ValueError` | `"No verb constructions were detected in any file under: {folder_path}"` |

`load_document()`, `construct()` 等の内部呼び出しで発生した例外は `BasicMultiFileVSFProcessor` でキャッチせず、呼び出し元へ伝播させる。

### Monitoring

本フィーチャーはログ出力機構を持たない。GUI 層（`notebook.py`）で `progress_callback` を活用して UI 上に進捗を表示する。

---

## Testing Strategy

### Unit Tests（`tests/test_multi_file_vsf_processor.py`）

テスト方針: spaCy モデルのロードコストを避けるため、`VSFConstructor`, `VerbConstructionTokenTableBuilder`, `VSFFrequencyTableMaker`, `VSFFrequencyTableSummarizer` はすべて `unittest.mock.MagicMock` でモックする。`TxtFileDocumentLoader` は `tmp_path` フィクスチャの実ファイルを使用するか、モックで代替する。

| # | テスト対象 | 検証内容 | Req |
|---|-----------|---------|-----|
| 1 | 抽象クラスの検証 | `MultiFileVSFProcessor` が `ABCMeta` インスタンスであること、直接インスタンス化できないこと、`BasicMultiFileVSFProcessor` がインスタンス化できること | 1.1 |
| 2 | 抽象プロパティ検証 | `MultiFileVSFProcessor` の5つのプロパティが `@abstractmethod` として宣言されていること | 1.3 |
| 3 | 正常系：複数ファイル処理 | 2件の `.txt` ファイルを持つ tmp フォルダを処理し、返り値の型が `tuple[pd.DataFrame, pd.DataFrame]` であること、`token_table` の columns と `freq_table` の index が期待通りであること | 2.3–2.8 |
| 4 | 存在しないパス | `FileNotFoundError` が raise されること | 4.1 |
| 5 | `.txt` ゼロ件フォルダ | `FileNotFoundError` が raise されること | 4.2 |
| 6 | `str` パスの受け入れ | `str` 型の `folder_path` が正常に処理されること | 4.3 |
| 7 | 進捗コールバック | `progress_callback` がファイル数回だけ呼ばれ、引数 `(1, 2, filename)`, `(2, 2, filename)` が正しいこと | 3.1–3.3 |
| 8 | コールバック `None` | `progress_callback=None` でも正常終了すること | 3.3 |
| 9 | ファイルパス指定 | `folder_path` にファイルパスを渡した場合に `NotADirectoryError` が raise されること | 4.4 |
| 10 | 動詞ゼロ処理結果 | すべてのファイルから動詞が検出されない場合に `ValueError` が raise されること | 4.5 |

### Integration Tests

spaCy モデルを実際にロードする統合テストは、CI 実行時間の考慮から既存の `test_vsf_constructor.py` 等のパターンに倣い、`scope="module"` フィクスチャで1回のみロードする。統合テストの追加は本フィーチャーのスコープ外とし、既存の統合テストで間接的に検証される。

---

## `pipeline/__init__.py` の更新

`BasicMultiFileVSFProcessor` と `MultiFileVSFProcessor` を import し `__all__` に追加する。

```python
from vsf_freq_counter.pipeline.multi_file_vsf_processor import (
    BasicMultiFileVSFProcessor,
    MultiFileVSFProcessor,
)

__all__ = [
    # ... 既存エントリ ...
    "MultiFileVSFProcessor",
    "BasicMultiFileVSFProcessor",
]
```
