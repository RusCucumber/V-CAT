# Design Document: marimo-verb-construction-gui

## Overview

本機能は、VSF Freq Counter パイプラインを marimo リアクティブ notebook として GUI 化し、研究者がコードを書かずにコーパスの VSF 頻度分析を完結できる環境を提供する。ユーザーは `.txt` ファイルを含むフォルダを指定してボタンを押すだけで、頻度表の生成・CSV 保存・コンコーダンス閲覧が行える。

実装は単一ファイル `src/notebook.py` として追加される。既存パイプライン（`BasicMultiFileVSFProcessor` およびその依存コンポーネント）は変更なしに再利用される。

### Goals

- 研究者がコードなしで `.txt` フォルダ → VSF 頻度表 → CSV 保存 → コンコーダンス閲覧を完結できる
- `BasicMultiFileVSFProcessor.process_folder()` の進捗コールバックを活用し、リアルタイム進捗を表示する
- spaCy モデルのロードを永続キャッシュで一回限りに制限し、起動時間を短縮する

### Non-Goals

- PyInstaller バンドル（`launcher.py` / `notebook.spec`）— 別 issue (#25 サブタスク)
- `COCATxtFileDocumentLoader` の切り替え UI — 将来拡張
- 複数フォルダの並列処理
- 既存 `src/app.py`（Flet）への変更

---

## Architecture

### Existing Architecture Analysis

既存コードベースはレイヤードアーキテクチャ＋抽象クラス駆動設計で構成されている。本機能が接触するのは以下の完成済みコンポーネントのみ：

- `BasicMultiFileVSFProcessor` — `process_folder(folder_path, progress_callback)` を公開
- `VerbTypeTaggedVSFConstructor` — 内部で `EnUdL1CombinedTrfParser` を初期化（重い副作用）
- `BasicVerbConstructionTokenTableBuilder`、`BasicVSFFrequencyTableMaker`、`BasicVSFFrequencyTableSummarizer` — データ処理

既存コードへの変更はゼロ。`notebook.py` は GUI レイヤーとしてパイプラインを呼び出すのみ。

### Architecture Pattern & Boundary Map

```mermaid
graph TB
    subgraph notebook_py[src/notebook.py]
        imports_cell[imports cell\nload_pipeline cached]
        folder_input_cell[folder_input cell\nmo.ui.file_browser]
        process_button_cell[process_button cell\nmo.ui.run_button]
        results_state_cell[results_state cell\nmo.state token_table/freq_table]
        processing_cell[processing cell\nmo.Thread]
        freq_table_view_cell[freq_table_view cell\nmo.ui.dataframe]
        save_button_cell[save_button cell\nmo.download]
        construction_selector_cell[construction_selector cell\nmo.ui.dropdown]
        concordance_view_cell[concordance_view cell\nmo.Html]
    end

    subgraph pipeline[vsf_freq_counter pipeline]
        processor[BasicMultiFileVSFProcessor\nprocess_folder]
        token_builder[BasicVerbConstructionTokenTableBuilder]
        freq_maker[BasicVSFFrequencyTableMaker]
        freq_summarizer[BasicVSFFrequencyTableSummarizer]
        parser[EnUdL1CombinedTrfParser]
    end

    imports_cell -->|インスタンス化| processor
    folder_input_cell -->|folder_path| processing_cell
    process_button_cell -->|mo.stop ゲート| processing_cell
    results_state_cell -->|set_results setter| processing_cell
    processing_cell -->|process_folder| processor
    processor --> token_builder
    processor --> freq_maker
    processor --> freq_summarizer
    parser -->|spaCy モデル| processor
    processing_cell -->|set_results 呼び出し| results_state_cell
    results_state_cell -->|token_table, freq_table| freq_table_view_cell
    results_state_cell -->|freq_table| save_button_cell
    results_state_cell -->|token_table, freq_table| construction_selector_cell
    construction_selector_cell -->|選択 verb_construction| concordance_view_cell
    results_state_cell -->|token_table| concordance_view_cell
```

**Architecture Integration**:
- Pattern: Single-file marimo reactive notebook（セル間依存グラフで状態伝播）
- 新規境界: `notebook.py` のみ（既存パイプラインへ一方向依存）
- Steering compliance: 既存の抽象クラス駆動設計・パイプラインアーキテクチャを侵犯しない

### Technology Stack

| Layer | Choice / Version | Role | Notes |
|-------|-----------------|------|-------|
| GUI Framework | marimo >= 0.10.0 | Reactive notebook UI | `pyproject.toml` に追加必要 |
| NLP Pipeline | spaCy 3.5.x | VSF 抽出 | 既存依存 |
| Data Processing | pandas 2.3+ | DataFrame 操作 | 既存依存 |
| Runtime | Python 3.11.9 | 実行環境 | `.python-version` でピン留め |
| Distribution (dev) | uv | 依存管理・起動 | `uv run marimo run src/notebook.py` |

---

## System Flows

### メイン処理フロー（シーケンス）

```mermaid
sequenceDiagram
    participant User
    participant folder_input as folder_input cell
    participant process_button as process_button cell
    participant processing as processing cell
    participant Processor as BasicMultiFileVSFProcessor
    participant freq_view as freq_table_view cell
    participant concordance as concordance_view cell

    User->>folder_input: フォルダ選択
    User->>process_button: Run クリック
    process_button->>processing: button.value=True でゲート解除
    processing->>Processor: process_folder(folder_path, progress_cb)
    loop 各 .txt ファイル
        Processor-->>processing: progress_callback(i, total, filename)
        processing-->>User: mo.status.progress_bar 更新
    end
    Processor-->>processing: token_table, freq_table
    processing->>freq_view: freq_table 渡す
    processing->>concordance: token_table 渡す
    User->>freq_view: ソート・フィルタ
    User->>concordance: verb_construction 選択 → ハイライト閲覧
```

### エラーフロー（状態遷移）

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Processing: Run ボタンクリック
    Processing --> Success: process_folder 完了
    Processing --> Error: 例外発生
    Error --> Idle: エラーメッセージ表示後
    Success --> Idle: 再度 Run クリック可
    Success --> Saving: Save ボタンクリック
    Saving --> Success: CSV 出力完了
    Saving --> SaveError: 書き込み失敗
    SaveError --> Success: エラーメッセージ表示後
```

---

## Requirements Traceability

| Req | Summary | Components | Contracts |
|-----|---------|------------|-----------|
| 1.1–1.3 | フォルダパス入力・ダイアログ・反映 | `folder_input` cell | State |
| 1.4 | フォルダ不正時エラー | `processing` cell | State |
| 2.1 | Run ボタン有効化 | `process_button` cell | State |
| 2.2 | `process_folder()` 呼び出し | `processing` cell | Service |
| 2.3 | 進捗表示 | `processing` cell | State |
| 2.4 | 結果 DataFrame 保持 | `results_state` cell（宣言）/ `processing` cell（setter 呼び出し） | State |
| 2.5 | 解析エラー表示 | `processing` cell | State |
| 3.1–3.4 | 頻度表インタラクティブビュー | `freq_table_view` cell | State |
| 4.1–4.4 | CSV 保存 | `save_button` cell | Batch |
| 5.1–5.5 | コンコーダンス・ハイライト表示 | `construction_selector`, `concordance_view` cells | State |
| 6.1–6.4 | 依存関係・配布・モデルロード | `pyproject.toml`, `imports` cell | — |

---

## Components and Interfaces

### コンポーネント概要

| Component | Layer | Intent | Req Coverage | Key Dependencies | Contracts |
|-----------|-------|--------|-------------|-----------------|-----------|
| `imports` cell | Infrastructure | spaCy モデルをキャッシュしてパイプラインを初期化 | 6.4 | spaCy, BasicMultiFileVSFProcessor (P0) | State |
| `folder_input` cell | UI | `mo.ui.file_browser` でフォルダを選択 | 1.1–1.3 | marimo (P0) | State |
| `process_button` cell | UI | Run ボタンで処理を明示的トリガー | 2.1 | marimo (P0) | State |
| `results_state` cell | Application | `mo.state()` で `token_table`・`freq_table` を宣言し reactive グラフに公開 | 2.4 | marimo (P0) | State |
| `processing` cell | Application | `mo.Thread` で `process_folder` を非同期実行し進捗表示。前回スレッドを停止後に新スレッド起動 | 1.4, 2.2–2.5 | processor (P0), mo.Thread (P0), set_results (P0) | Service, State |
| `freq_table_view` cell | UI | `mo.ui.dataframe` で頻度表を表示 | 3.1–3.4 | freq_table (P0) | State |
| `save_button` cell | UI | `mo.download` で CSV ダウンロード | 4.1–4.4 | freq_table (P0) | Batch |
| `construction_selector` cell | UI | `mo.ui.dropdown` で verb_construction を選択 | 5.1 | freq_table (P0) | State |
| `concordance_view` cell | UI | `mo.Html` でハイライト HTML を表示 | 5.2–5.5 | token_table (P0), selected (P0) | State |
| `highlight_sentence` function | Logic | sentence_tokens と token_ids を parse して `<mark>` HTML 生成 | 5.3–5.4 | — | Service |

---

### Infrastructure Layer

#### `imports` cell

| Field | Detail |
|-------|--------|
| Intent | spaCy モデルを `@mo.persistent_cache` でキャッシュし、`BasicMultiFileVSFProcessor` インスタンスを生成 |
| Requirements | 6.4 |

**Responsibilities & Constraints**

- `@mo.persistent_cache` を適用した `load_pipeline()` 関数を定義し、初回のみモデルロードを実行する
- `BasicMultiFileVSFProcessor` のインスタンスを `processor` 変数として公開し、`processing` cell から参照される
- `spacy.prefer_gpu()` は `EnUdL1CombinedTrfParser.__init__()` 内で呼ばれるため、この cell での GPU 設定は不要

**Dependencies**

- External: `vsf_freq_counter` パッケージ、spaCy モデル 2 種（P0）
- External: `marimo >= 0.10.0`（P0）

**Contracts**: State [ ✓ ]

##### State Management

```python
@mo.persistent_cache
def load_pipeline() -> BasicMultiFileVSFProcessor:
    ...

processor: BasicMultiFileVSFProcessor = load_pipeline()
```

- **State model**: `processor` は不変のシングルトンとして notebook スコープに公開
- **Persistence**: `.marimo_cache/` にディスクキャッシュ。モデル更新時は手動削除
- **Concurrency strategy**: `@mo.persistent_cache` は同一プロセスで一度だけ実行されることを保証

---

### Application Layer

#### `results_state` cell

| Field | Detail |
|-------|--------|
| Intent | `mo.state()` で `token_table`・`freq_table`・`current_thread` を宣言し、`processing` cell のスレッドから setter 経由で更新できる reactive 変数として notebook スコープに公開する |
| Requirements | 2.4 |

**Responsibilities & Constraints**

- `(token_table, set_token_table)` および `(freq_table, set_freq_table)` を `mo.state(None)` で宣言する
- `(current_thread, set_current_thread)` を `mo.state(None)` で宣言し、実行中スレッドの参照を notebook スコープで永続管理する
- このセルを `processing` cell より前に配置し、setter を `processing` cell からの参照先として確立する
- 初期値はすべて `None`

**Contracts**: State [ ✓ ]

##### State Management

```python
# results_state cell（processing cell より前に配置）
token_table, set_token_table = mo.state(None)
freq_table, set_freq_table = mo.state(None)
current_thread, set_current_thread = mo.state(None)
```

- **State model**: `token_table` / `freq_table` は `None`（未完了）または `pd.DataFrame`（完了後）
- **State model**: `current_thread` は `None`（スレッド未起動）または `mo.Thread` インスタンス（実行中 or 完了済み）
- **Update path**: `processing` cell の `mo.Thread` 内から `set_token_table(df)` / `set_freq_table(df)` を呼び出す
- **Update path**: `processing` cell でスレッド起動直後に `set_current_thread(thread)` を呼び出す
- **Reactive propagation**: `set_token_table` / `set_freq_table` 呼び出しにより `freq_table_view`, `save_button`, `construction_selector`, `concordance_view` の各 cell が自動再実行される
- **Note**: `set_current_thread` の setter 呼び出しは `processing` cell を再トリガーしないよう、`mo.stop` ゲートが先に評価される cell 順序を維持すること

---

#### `processing` cell

| Field | Detail |
|-------|--------|
| Intent | Run ボタンのゲートを確認後、`current_thread` state 経由で前回スレッドを停止してから `mo.Thread` で `process_folder()` を非同期実行し、結果を `set_token_table` / `set_freq_table` 経由で reactive グラフに反映する |
| Requirements | 1.4, 2.2, 2.3, 2.4, 2.5 |

**Responsibilities & Constraints**

- `mo.stop(not process_button.value)` で Run ボタン未クリック時は実行しない（要件 2.2 のゲート）
- 新スレッド起動前に `current_thread` state を参照し、`current_thread.should_exit = True` で前回スレッドを停止する（二重実行保護）
- `mo.Thread` でブロッキング処理をバックグラウンド実行（UI 非ブロッキング）
- スレッド起動直後に `set_current_thread(thread)` を呼び出してスレッド参照を永続化する
- `progress_callback` を `mo.status.progress_bar()` に結びつけて進捗を表示（要件 2.3）
- `FileNotFoundError`, `NotADirectoryError`, `ValueError` をキャッチしてエラーメッセージを `mo.callout()` で表示（要件 1.4, 2.5）
- 成功時は `set_token_table(token_table)` / `set_freq_table(freq_table)` を呼び出して結果を公開（要件 2.4）

**Dependencies**

- Inbound: `process_button.value`（mo.ui.run_button）— ゲート条件 (P0)
- Inbound: `folder_input.path(0)`（mo.ui.file_browser）— フォルダパス (P0)
- Inbound: `current_thread`, `set_current_thread`（results_state cell）— 前回スレッド参照と更新用 setter (P0)
- Inbound: `set_token_table`, `set_freq_table`（results_state cell）— 結果公開用 setter (P0)
- Outbound: `processor.process_folder()`（BasicMultiFileVSFProcessor）— 処理実行 (P0)

**Contracts**: Service [ ✓ ] / State [ ✓ ]

##### Service Interface（概念的型定義）

```python
def run_processing(
    folder_path: Path,
    processor: BasicMultiFileVSFProcessor,
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """
    Returns:
        (token_table, freq_table): 処理成功時
        None: エラー発生時（エラー表示は副作用として実施）
    Raises:
        なし（すべての例外は内部でキャッチし UI 表示）
    """
```

**Preconditions**: `folder_path` が有効なディレクトリを指す（無効時は内部で処理）  
**Postconditions**: 成功時は `set_token_table` / `set_freq_table` 経由で後続 cell が更新される  
**Invariants**: `token_table.columns` に `sentence_tokens`, `token_ids`, `sentence_token_ids` が含まれる

**Implementation Notes**

- **`mo.status.progress_bar()` はスレッド関数の内部で生成すること**（外部で生成してスレッドへ渡すと marimo フロントエンドへの更新が届かない既知の問題: Issue #8402）。スレッド関数内で `progress_bar` を生成し、その `update()` を `progress_callback` として `process_folder()` に渡す:
  ```python
  # mo.Thread の target 関数内（外部から progress_bar を渡してはいけない）
  def run_processing():
      total = len(list(Path(folder_path).glob("*.txt")))
      with mo.status.progress_bar(total=total) as bar:
          def progress_callback(i: int, total: int, filename: str) -> None:
              if thread.should_exit:
                  raise InterruptedError
              bar.update(increment=1, title=filename)
          result = processor.process_folder(folder_path, progress_callback)
      # 成功時: set_token_table / set_freq_table を呼び出す
  ```
- スレッド関数の先頭で `thread.should_exit` を定期チェックし、`True` の場合は処理を中断する
- 前回スレッドの停止パターン（`current_thread` は `results_state` cell で `mo.state()` 管理されるため、セル再実行をまたいで参照が保持される）:
  ```python
  # processing cell（スレッド起動前）
  if current_thread is not None:
      current_thread.should_exit = True
  thread = mo.Thread(target=run_processing, ...)
  thread.start()
  set_current_thread(thread)  # mo.state 経由で永続化
  ```
- 成功時: `set_token_table(result_token_table)` / `set_freq_table(result_freq_table)` をスレッド末尾で呼び出す
- エラー時の表示には `mo.callout(kind="danger")` を使用

---

### UI Layer

#### `folder_input` cell

| Field | Detail |
|-------|--------|
| Intent | `mo.ui.file_browser(selection_mode="directory")` でフォルダパスをユーザーから取得する |
| Requirements | 1.1, 1.2, 1.3 |

**Responsibilities & Constraints**

- `mo.ui.file_browser` コンポーネントを `folder_input` 変数として定義する
- `folder_input.path(0)` が `pathlib.Path` を返す
- 要件 1.4 の検証（フォルダ存在・`.txt` ファイル有無）は `processing` cell の責務

**Contracts**: State [ ✓ ]

##### State Management

```python
folder_input: mo.ui.file_browser = mo.ui.file_browser(
    selection_mode="directory",
    multiple=False,
)
```

- **State model**: `folder_input.path(0)` はユーザー選択後に `Path` を返す。未選択時は `None`

**Implementation Notes**

- tkinter `filedialog` は marimo の web ランタイムと競合するため使用しない（`research.md` Topic 1 参照）
- 要件 1.2 の「Browse ボタン」は `mo.ui.file_browser` の UI で代替される

---

#### `process_button` cell

| Field | Detail |
|-------|--------|
| Intent | `mo.ui.run_button()` を定義し、`processing` cell の実行をゲートする |
| Requirements | 2.1 |

**Contracts**: State [ ✓ ]

##### State Management

```python
process_button: mo.ui.run_button = mo.ui.run_button(label="Run Analysis")
```

- `process_button.value` はクリック時 `True`、実行後自動リセット

---

#### `freq_table_view` cell

| Field | Detail |
|-------|--------|
| Intent | `mo.ui.dataframe()` で `freq_table` をインタラクティブに表示する |
| Requirements | 3.1, 3.2, 3.3, 3.4 |

**Dependencies**

- Inbound: `freq_table`（results_state cell）— `set_freq_table` で更新される reactive state (P0)

**Contracts**: State [ ✓ ]

##### State Management

```python
mo.ui.dataframe(freq_table.reset_index())
```

- `freq_table.reset_index()` を必ず呼ぶ（MultiIndex 表示バグ回避: GitHub Issue #5085）
- `reset_index()` 後は `verb`, `construction`, `verb_construction` が通常列として追加される

**Implementation Notes**

- `freq_table` が `None`（処理未完了）の場合は `mo.stop()` またはコンディショナル表示で非表示にする（要件 3.4）

---

#### `save_button` cell

| Field | Detail |
|-------|--------|
| Intent | `mo.download()` で `freq_table` を CSV としてダウンロード提供する |
| Requirements | 4.1, 4.2, 4.3, 4.4 |

**Dependencies**

- Inbound: `freq_table`（results_state cell）— `set_freq_table` で更新される reactive state (P0)

**Contracts**: Batch [ ✓ ]

##### Batch / Job Contract

- **Trigger**: Save ボタン（`mo.download()`）クリック
- **Input**: `freq_table`（MultiIndex 付き `pd.DataFrame`）
- **Output**: CSV ファイル（`freq_table.to_csv()`、`index=True` でインデックス列を含む）
- **Error**: I/O 失敗時は `mo.callout(kind="danger")` で通知（要件 4.4）

---

#### `construction_selector` cell

| Field | Detail |
|-------|--------|
| Intent | `freq_table` の `verb_construction` ユニーク値を `mo.ui.dropdown()` に表示 |
| Requirements | 5.1 |

**Dependencies**

- Inbound: `freq_table`（results_state cell）— `set_freq_table` で更新される reactive state (P0)

**Contracts**: State [ ✓ ]

##### State Management

```python
construction_selector: mo.ui.dropdown = mo.ui.dropdown(
    options=freq_table.index.get_level_values("verb_construction").unique().tolist()
)
```

- `freq_table` が `None` の場合はコンポーネントを非表示にする

---

#### `concordance_view` cell

| Field | Detail |
|-------|--------|
| Intent | 選択された `verb_construction` を含む例文を `mo.Html()` でハイライト表示する |
| Requirements | 5.2, 5.3, 5.4, 5.5 |

**Dependencies**

- Inbound: `token_table`（results_state cell）— `set_token_table` で更新される reactive state (P0)
- Inbound: `construction_selector.value`（construction_selector cell）— 選択された verb_construction (P0)

**Contracts**: State [ ✓ ]

##### State Management

- `construction_selector.value` が変化するたびにリアクティブ再実行
- 例文が存在しない場合は「例文が見つかりません」メッセージを表示（要件 5.5）

---

### Logic Layer

#### `highlight_sentence` function

| Field | Detail |
|-------|--------|
| Intent | `token_table` の1行から HTML ハイライト付き例文文字列を生成する純粋関数 |
| Requirements | 5.3, 5.4 |

**Contracts**: Service [ ✓ ]

##### Service Interface

```python
def highlight_sentence(
    sentence_tokens: str,    # ast.literal_eval で list[str] に変換
    token_ids: str,          # ast.literal_eval で list[int] に変換  
    sentence_token_ids: str, # ast.literal_eval で list[int] に変換
) -> str:
    """
    Returns:
        HTML string: construction に属するトークンを <mark>...</mark> で包んだ例文 HTML
    Raises:
        ValueError: sentence_tokens / token_ids のパースに失敗した場合
    """
```

**Preconditions**: 各引数は `ast.literal_eval()` でパース可能な文字列表現のリスト  
**Postconditions**: 返り値は `<mark>` タグを含む HTML 文字列  
**Invariants**: `sentence_tokens` の長さは `sentence_token_ids` の長さと等しい

**Implementation Notes**

- `ast.literal_eval()` で文字列 → リスト変換。`SyntaxError` / `ValueError` は呼び出し元でキャッチ
- `token_ids`（construction トークン）と `sentence_token_ids`（全文トークン）の集合差分でハイライト対象を特定
- XSS を避けるため `sentence_tokens` の各トークンは HTML エスケープ（`html.escape()`）してから `<mark>` を適用

---

## Data Models

### Domain Model

```
token_table (pd.DataFrame)
  - verb: str — 動詞の lemma
  - construction: str — VSF 文字列
  - tokens: str — construction トークンのリスト表現
  - token_ids: str — construction トークンの doc 内 ID リスト表現
  - sentence: str — 元の文テキスト
  - sentence_tokens: str — 文全体のトークンリスト表現
  - sentence_token_ids: str — 文全体トークンの doc 内 ID リスト表現

freq_table (pd.DataFrame, MultiIndex)
  - Index: verb, construction, verb_construction
  - verb_frequency: float
  - construction_frequency: float
  - verb_construction_frequency: float
  - normalized_verb_frequency: float
  - normalized_construction_frequency: float
  - normalized_verb_construction_frequency: float
```

**Invariants**:
- `token_table` の `token_ids` と `sentence_token_ids` の各要素は集合として `token_ids ⊆ sentence_token_ids`
- `freq_table` の `verb_construction_frequency` は常に正の整数（`BasicVSFFrequencyTableMaker` 保証）

---

## Error Handling

### Error Strategy

ユーザー起因のエラー（フォルダ不正、ファイルなし）は `mo.callout(kind="danger")` でインライン表示し、処理を停止する。システムエラー（spaCy 内部エラー）は同様に表示し、スタックトレースをコンソールログに出力する。

### Error Categories and Responses

| エラー種別 | 発生源 | 対応 |
|-----------|--------|------|
| `FileNotFoundError`（フォルダ不在） | `process_folder()` | `mo.callout("フォルダが見つかりません: {path}", kind="danger")` |
| `NotADirectoryError` | `process_folder()` | `mo.callout("選択されたパスはディレクトリではありません", kind="danger")` |
| `FileNotFoundError`（.txt なし） | `process_folder()` | `mo.callout("フォルダ内に .txt ファイルが見つかりません", kind="danger")` |
| `ValueError`（動詞構文なし） | `process_folder()` | `mo.callout("動詞構文が検出されませんでした", kind="danger")` |
| `SyntaxError` / `ValueError` in `highlight_sentence` | concordance_view | 当該行をスキップし表示継続 |
| CSV 書き込み失敗 | save_button | `mo.callout("保存に失敗しました: {reason}", kind="danger")` |

---

## Testing Strategy

### Unit Tests

- `highlight_sentence()` に対して `tests/test_notebook.py` を作成:
  1. 正常系: 1トークンをハイライト、複数トークンをハイライト
  2. 例外系: `sentence_token_ids` の部分集合でない `token_ids` の挙動
  3. XSS 対策: HTML 特殊文字（`<`, `>`, `&`）を含む `sentence_tokens` のエスケープ確認
  4. パース失敗系: 不正な文字列入力での `ValueError` 発生確認

### Integration Tests

- `BasicMultiFileVSFProcessor` のテストは既存 `tests/test_multi_file_vsf_processor.py` でカバー済み
- `notebook.py` のセル動作は `uv run marimo run src/notebook.py` による手動確認で実施

### Manual / E2E Tests

1. フォルダ選択 → Run クリック → 進捗バー表示 → 頻度表表示
2. 存在しないフォルダを選択 → エラーメッセージ表示確認
3. CSV 保存 → ファイル内容確認（インデックス列含む）
4. `verb_construction` 選択 → ハイライト表示確認
5. 例文が存在しない `verb_construction` 選択 → 「例文が見つかりません」表示確認

---

## Optional Sections

### Performance & Scalability

- **spaCy モデルロード**: `@mo.persistent_cache` により初回のみ実行（推定 30〜90 秒 → 2 回目以降 < 1 秒）
- **バンドルサイズ**: spaCy transformer モデル込みで 1〜2 GB（`plan.md` 記載）。PyInstaller バンドル時の考慮事項であり、本機能スコープ外
- **大規模コーパス**: `mo.Thread` によるバックグラウンド実行で UI はノンブロッキング。進捗は `mo.status.progress_bar()` で可視化

---

## Supporting References

- ギャップ分析: `.kiro/specs/marimo-verb-construction-gui/gap-analysis.md`
- API 調査・設計判断根拠: `.kiro/specs/marimo-verb-construction-gui/research.md`
- 実装プラン（初期構想）: `plan.md`
- 親 Issue: GitHub #25、当該 Issue: GitHub #27

### Flet との共存について

本設計は `src/notebook.py`（marimo）を既存 `src/app.py`（Flet）と並存する独立した GUI エントリーポイントとして追加する。両者はそれぞれ独立したプロセスで起動するため UI ランタイムの競合は発生しない。`pyproject.toml` への `marimo >= 0.10.0` 追加は `uv add marimo` で事前確認済みであること（実装着手前に確認）。ステアリング `tech.md` も GUI Framework 欄を更新済み（`marimo notebook を追加 GUI エントリーポイントとして併存`）。
