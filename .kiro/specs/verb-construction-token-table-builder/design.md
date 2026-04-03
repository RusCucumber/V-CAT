# Design Document: verb-construction-token-table-builder

## Overview

本機能は、VSF 解析パイプラインにおいて動詞・構文・トークン・文情報を一元管理する `pd.DataFrame` を構築するコンポーネントを提供する。動詞トークンリスト・VSF 文字列リスト・VSF トークンリストを入力として受け取り、5 カラム（`verb` / `construction` / `tokens` / `token_ids` / `sentence`）のテーブルを返す。

**Purpose**: NLP 研究者が VSF パイプラインの出力をトークンレベルで詳細分析・エクスポートできるようにする。  
**Users**: 第二言語習得（SLA）研究者が動詞統語パターンの詳細確認や教材開発に利用する。  
**Impact**: 既存パイプラインへの影響なし。新規モジュールを追加し、`pipeline/__init__.py` の `__all__` を拡張する。

### Goals

- ABCMeta パターンに準拠した拡張可能な抽象インターフェースを提供する
- `BasicVerbConstructionTokenTableBuilder` として即座に利用可能な具体実装を提供する
- `None` を含む上流出力をそのまま受け取り、内部で不適格行を除外する

### Non-Goals

- 頻度集計・正規化（`VSFFrequencyTableMaker` の責務）
- GUI / CSV エクスポート処理
- 新しい VSF 定義アルゴリズムの追加

---

## Requirements Traceability

| Requirement | Summary | Components | Interfaces | Flows |
|-------------|---------|------------|------------|-------|
| 1.1–1.4 | 抽象クラス定義 | `VerbConstructionTokenTableBuilder` | `build_verb_construction_token_table`（抽象） | — |
| 2.1–2.4 | 具体クラス実装 | `BasicVerbConstructionTokenTableBuilder` | `build_verb_construction_token_table`（具体） | DataFrame 構築フロー |
| 3.1–3.5 | DataFrame カラム仕様 | `BasicVerbConstructionTokenTableBuilder` | — | カラム変換ロジック |
| 4.1–4.2 | 入力バリデーション | `BasicVerbConstructionTokenTableBuilder` | `validate_all_lengths_same` | 例外送出・None 除外 |
| 5.1–5.4 | ファイル配置・命名規則 | 両クラス | `pipeline/__init__.py` | — |

---

## Architecture

### Existing Architecture Analysis

既存の `pipeline/` モジュールは以下の設計パターンを採用している：

- **ABCMeta + 具体クラス（同一ファイル内）**: `VSFFrequencyTableMaker` / `BasicVSFFrequencyTableMaker` が最近接パターン
- **入力バリデーション**: `validate_all_lengths_same`（`vsf_freq_counter.common.value_checker`）を共通利用
- **pandas**: `pd.DataFrame` の構築・操作（既導入）
- **`pipeline/__init__.py`**: 全パブリッククラスを `__all__` で管理

### Architecture Pattern & Boundary Map

```mermaid
graph TB
    VSFConstructor[VSFConstructor]
    VSFStringConstructor[VSFStringConstructor]
    Builder[VerbConstructionTokenTableBuilder]
    BasicBuilder[BasicVerbConstructionTokenTableBuilder]
    FreqMaker[VSFFrequencyTableMaker]
    DataFrame[pd.DataFrame]
    Validator[validate_all_lengths_same]

    VSFConstructor --> VSFStringConstructor
    VSFStringConstructor -->|verb_list, vsf_string, vsf_token_list| Builder
    Builder --> BasicBuilder
    BasicBuilder --> Validator
    BasicBuilder --> DataFrame
    VSFConstructor -->|verb_list, vsf_string_list| FreqMaker
```

**Architecture Integration**:
- Selected pattern: ABCMeta + 具体クラス（既存パターンの踏襲）
- Domain boundary: `pipeline/` レイヤー内の独立したビルダー責務
- Existing patterns preserved: ABCMeta, `validate_all_lengths_same`, 絶対インポート
- New component rationale: `VSFFrequencyTableMaker` とは責務が異なる（トークン詳細 vs 頻度集計）
- Steering compliance: `structure.md` の「抽象クラス + 具体クラス」パターン、`snake_case` ファイル名、`PascalCase` クラス名

### Technology Stack

| Layer | Choice / Version | Role in Feature | Notes |
|-------|------------------|-----------------|-------|
| NLP Framework | spaCy 3.5.x | `Token.lemma_`, `Token.i`, `Token.sent` の取得 | 既導入。新規依存なし。 |
| Data Processing | pandas 2.3+ | DataFrame 構築・`dropna()` | 既導入。新規依存なし。 |
| Language | Python 3.11.9 | 型ヒント (`list[X \| None]`、Union 構文) | 既ピン留め。 |

---

## System Flows

### DataFrame 構築フロー

```mermaid
graph TB
    Input[verb_list, vsf_string, vsf_token_list]
    Validate[validate_all_lengths_same]
    ZipRows[zip 各インデックスを結合]
    CheckNone{vsf_string_i is None?}
    Skip[行をスキップ]
    BuildRow[各カラム値を構築]
    Append[行データをリストに追加]
    BuildDF[pd.DataFrame を構築]
    Output[pd.DataFrame]

    Input --> Validate
    Validate --> ZipRows
    ZipRows --> CheckNone
    CheckNone -->|Yes| Skip
    CheckNone -->|No| BuildRow
    BuildRow --> Append
    Skip --> ZipRows
    Append --> ZipRows
    ZipRows -->|全行処理完了| BuildDF
    BuildDF --> Output
```

**Key Decisions**:
- `None` 行の除外は `.dropna()` ではなく、ループ内の条件分岐で行う。これは `vsf_token_list[i]` が `None` の場合に `Token` アクセスを防ぐためである。
- `pd.DataFrame` の構築は必ず `columns=["verb", "construction", "tokens", "token_ids", "sentence"]` を明示して行う。これにより、全行がスキップされた場合（空入力・全 None）でも 5 カラム構造が保証される。`pd.DataFrame([])` はカラムなしの空 DataFrame を返すため、この指定は必須である。

---

## Components and Interfaces

### Component Summary

| Component | Domain/Layer | Intent | Req Coverage | Key Dependencies | Contracts |
|-----------|--------------|--------|--------------|------------------|-----------|
| `VerbConstructionTokenTableBuilder` | Pipeline | 抽象インターフェース定義 | 1.1–1.4, 5.1–5.4 | ABCMeta | Service |
| `BasicVerbConstructionTokenTableBuilder` | Pipeline | DataFrame 構築の具体実装 | 2.1–2.4, 3.1–3.5, 4.1–4.2 | `validate_all_lengths_same`, pandas, spaCy Token | Service |

---

### Pipeline Layer

#### VerbConstructionTokenTableBuilder

| Field | Detail |
|-------|--------|
| Intent | `build_verb_construction_token_table` の抽象インターフェースを定義し、将来の具体実装を規定する |
| Requirements | 1.1, 1.2, 1.3, 1.4, 5.1, 5.2, 5.3, 5.4 |

**Responsibilities & Constraints**
- `ABCMeta` を基底メタクラスとして使用する
- `build_verb_construction_token_table` を唯一の抽象メソッドとして定義する
- 引数型・戻り値型を明示した型ヒントを付与する

**Dependencies**
- External: `abc.ABCMeta`, `abc.abstractmethod` — 抽象クラス定義（P0）
- External: `spacy.tokens.Token` — 引数・戻り値の型（P0）
- External: `pandas.DataFrame` — 戻り値の型（P0）

**Contracts**: Service [x]

##### Service Interface

```python
from abc import ABCMeta, abstractmethod
import pandas as pd
from spacy.tokens import Token

class VerbConstructionTokenTableBuilder(metaclass=ABCMeta):
    @abstractmethod
    def build_verb_construction_token_table(
        self,
        verb_list: list[Token],
        vsf_string: list[str | None],
        vsf_token_list: list[list[Token] | None]
    ) -> pd.DataFrame:
        raise NotImplementedError

    def __call__(
        self,
        verb_list: list[Token],
        vsf_string: list[str | None],
        vsf_token_list: list[list[Token] | None]
    ) -> pd.DataFrame:
        return self.build_verb_construction_token_table(verb_list, vsf_string, vsf_token_list)
```

- Preconditions: `len(verb_list) == len(vsf_string) == len(vsf_token_list)`
- Postconditions: 戻り値は `verb`, `construction`, `tokens`, `token_ids`, `sentence` の 5 カラムを持つ `pd.DataFrame`。`vsf_string[i]` が `None` の行は除外される。
- Invariants: 入力リストの長さ不一致時は `ValueError` を送出する
- Assumption: `vsf_string[i]` と `vsf_token_list[i]` は上流（`VSFStringConstructor`）で同期して `None` になることが保証される。`vsf_string[i] is None` のチェックにより `vsf_token_list[i]` へのアクセスは発生しない。この同期保証のバリデーションは `vsf_freq_counter.common` への将来的な追加として Issue #18 で追跡する。

**Implementation Notes**
- Integration: 抽象クラスのみ。具体実装は `BasicVerbConstructionTokenTableBuilder` が提供する。

---

#### BasicVerbConstructionTokenTableBuilder

| Field | Detail |
|-------|--------|
| Intent | `VerbConstructionTokenTableBuilder` の標準実装。5 カラム DataFrame を構築する。 |
| Requirements | 2.1, 2.2, 2.3, 2.4, 3.1, 3.2, 3.3, 3.4, 3.5, 4.1, 4.2 |

**Responsibilities & Constraints**
- `VerbConstructionTokenTableBuilder` を継承し、`build_verb_construction_token_table` を実装する
- `validate_all_lengths_same` で入力バリデーションを行う（4.1）
- `vsf_string[i]` が `None` の場合、その行を DataFrame から除外する（4.2）
- `tokens` / `token_ids` カラムの値は `str(list)` で文字列化する（3.3, 3.4）

**Dependencies**
- Inbound: 呼び出し元（`VSFFrequencyCorpusBuilder` 等） — パイプライン結合（P1）
- Outbound: `validate_all_lengths_same` — 入力バリデーション（P0）
- External: `spacy.tokens.Token` — `lemma_`, `i`, `sent.text` のアクセス（P0）
- External: `pandas.DataFrame` — テーブル構築（P0）

**Contracts**: Service [x]

##### Service Interface

```python
class BasicVerbConstructionTokenTableBuilder(VerbConstructionTokenTableBuilder):
    def build_verb_construction_token_table(
        self,
        verb_list: list[Token],
        vsf_string: list[str | None],
        vsf_token_list: list[list[Token] | None]
    ) -> pd.DataFrame: ...
```

- Preconditions: `len(verb_list) == len(vsf_string) == len(vsf_token_list)`（`validate_all_lengths_same` で保証）
- Postconditions:
  - `vsf_string[i]` が `None` でない行のみを含む DataFrame を返す
  - `verb` カラム: `verb_list[i].lemma_`（str）
  - `construction` カラム: `vsf_string[i]`（str）
  - `tokens` カラム: `vsf_token_list[i]` の各トークンについて、`verb_list[i]` と同一トークンであれば `lemma_`、それ以外は `text` を使用して結合した `str(list)` 形式（str）。構築ロジック: `str([t.lemma_ if t == verb_list[i] else t.text for t in vsf_token_list[i]])`
  - `token_ids` カラム: `vsf_token_list[i]` の各トークンの `token.i` を結合した `str(list)` 形式（str）
  - `sentence` カラム: `verb_list[i].sent.text`（str）
- Invariants: 長さ不一致時は `ValueError`; `None` 行は除外されるが例外は送出しない

**Implementation Notes**
- Integration: `pipeline/__init__.py` の `__all__` に `VerbConstructionTokenTableBuilder` と `BasicVerbConstructionTokenTableBuilder` を追加する（5.4）
- Validation: `validate_all_lengths_same(verb_list, vsf_string, vsf_token_list)` をメソッド冒頭で呼び出す
- Risks: `Token.sent` は spaCy の依存構造解析（parser）が実行済みの `Doc` 上でのみ有効。テスト時は解析済み `Doc` を使用すること。

---

## Data Models

### Domain Model

本モジュールのドメインオブジェクトは spaCy `Token`（入力）と `pd.DataFrame`（出力）のみ。新たなエンティティ・集約は定義しない。

### Logical Data Model: Output DataFrame

| カラム名 | Python 型 | 説明 | 例 |
|---------|----------|------|-----|
| `verb` | `str` | 動詞の lemma | `"have"` |
| `construction` | `str` | VSF 文字列 | `"v-obj"` |
| `tokens` | `str` | `str(list)` 形式のトークン列（verb は lemma、他は text） | `"['have', 'book']"` |
| `token_ids` | `str` | `str(list)` 形式のトークン ID 列（`Token.i`） | `"[1, 3]"` |
| `sentence` | `str` | 元文のテキスト（`Token.sent.text`） | `"I have a book."` |

**Consistency & Integrity**:
- `vsf_string[i]` が `None` の行は出力に含まれない
- インデックスはデフォルトの RangeIndex（リセット不要）

---

## Error Handling

### Error Strategy

入力エラーは早期検出（Fail Fast）を原則とする。

### Error Categories and Responses

| エラー種別 | 条件 | 対応 |
|-----------|------|------|
| `ValueError` | `verb_list`, `vsf_string`, `vsf_token_list` の長さが不一致 | `validate_all_lengths_same` が `ValueError` を送出 |
| 行除外（例外なし） | `vsf_string[i] is None` | 当該行をスキップし DataFrame に含めない |
| `AttributeError`（予防） | `Token.sent` が未解析 `Doc` で呼ばれた場合 | テスト・利用側が解析済み Doc を使用することで回避 |

---

## Testing Strategy

### Unit Tests

1. **正常系: 基本 DataFrame 構築**
   - 全 `vsf_string` が非 None の場合に 5 カラム DataFrame が返ること
   - 各カラムの値・型が仕様どおりであること（`verb` = lemma, `tokens` = `str(list)` 等）
   
2. **正常系: None 行の除外**
   - `vsf_string[i] = None` の行が出力 DataFrame に含まれないこと
   - 全行が `None` の場合は空 DataFrame が返ること

3. **正常系: `tokens` / `token_ids` の文字列表現**
   - `tokens` カラムが `str(list)` 形式（verb lemma + 他 token text）であること
   - `token_ids` カラムが `str(list)` 形式（`Token.i` の整数リスト）であること

4. **異常系: 入力長の不一致**
   - `verb_list` と `vsf_string` の長さが異なる場合に `ValueError` が送出されること
   - `verb_list` と `vsf_token_list` の長さが異なる場合に `ValueError` が送出されること

5. **境界値: 空入力**
   - 全引数が空リストの場合に空 DataFrame（5 カラム）が返ること

### テストファイル配置

- `tests/test_verb_construction_token_table_builder.py`
- テストフィクスチャは `spacy.tokens.Doc` / `Token` をモックで構成（`en_ud_L1_combined_trf` 不使用）
- `Token.sent` のモック: `token.sent.text` を `PropertyMock` で設定
