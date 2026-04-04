# Research & Design Decisions

---
**Purpose**: Capture discovery findings, architectural investigations, and rationale that inform the technical design.

---

## Summary
- **Feature**: `multi-file-vsf-processor`
- **Discovery Scope**: Extension（既存パイプラインへの新モジュール追加）
- **Key Findings**:
  - 全5つの依存コンポーネントは既実装済みで `pipeline/__init__.py` から公開されており、新規依存ライブラリは不要
  - `VSFConstructor.construct()` の返り値は `list[tuple[str, list[Token]] | tuple[None, None]]` であり、index 0 が VSF 文字列、index 1 がトークンリスト
  - spaCy Token のライフタイムは親 Doc オブジェクトに依存するため、`build_verb_construction_token_table` を `construct()` の直後（同じループイテレーション内）で呼ぶことが必須

## Research Log

### Token ライフタイム問題

- **Context**: plan.md に「Token ライフタイム問題を自然に回避」と記載されており、実装上の制約として調査が必要
- **Sources Consulted**: `src/vsf_freq_counter/pipeline/vsf_constructor.py`, spaCy ドキュメント（Doc オブジェクトのスコープ）
- **Findings**:
  - spaCy の `Token` オブジェクトは親 `Doc` への参照を保持する。`Doc` が GC されると `Token.sent` や `Token.i` 等にアクセス不能になる
  - `VerbConstructionTokenTableBuilder.build_verb_construction_token_table()` の内部で `verb.sent.text`, `verb.sent` 等を参照しているため、この呼び出しが完了するまで doc が生存している必要がある
  - `EnUdL1CombinedTrfParser.__call__` は `spacy.Language.pipe` ではなく `nlp(text)` を呼ぶ実装であるため、ループ変数 `doc` が上書きされるタイミングで前の Doc が解放される可能性がある
- **Implications**: 実装では `construct()` → `build_verb_construction_token_table()` を同一イテレーション内で連続呼び出しし、Doc 参照を保持した状態で文字列化を完了させるよう強制する。設計上の不変条件としてコメントで明示する。

### `construct()` 返り値の構造

- **Context**: `vsf_constructor.construct(doc)` の返り値を `VerbConstructionTokenTableBuilder` と `BasicVSFFrequencyTableMaker` に渡す際の変換方法を確認
- **Sources Consulted**: `src/vsf_freq_counter/pipeline/vsf_constructor.py` (line 26), `src/vsf_freq_counter/vsf_frequency_corpus_builder.py` (line 62-69)
- **Findings**:
  - 型: `tuple[list[Token], list[tuple[str, list[Token]] | tuple[None, None]]]`
  - `vsf_result_list[i][0]` → `str | None`（VSF 文字列）
  - `vsf_result_list[i][1]` → `list[Token] | None`（構成トークン）
  - 既存の `vsf_frequency_corpus_builder.py` では `[item[0] for item in vsf_result_list]` でリスト展開している
- **Implications**: `process_folder` 内でリスト内包表記で `vsf_string` と `vsf_tokens` を分離してから各 builder に渡す。

### 抽象プロパティの宣言スタイル

- **Context**: プロジェクト内に `@property @abstractmethod` を抽象クラスに持つパターン（`VSFConstructor`）と、具体クラスのみに `@property` を持つパターン（`VSFFrequencyTableMaker`）が混在している
- **Sources Consulted**: `src/vsf_freq_counter/pipeline/vsf_constructor.py`, `src/vsf_freq_counter/pipeline/vsf_frequency_table_maker.py`
- **Findings**:
  - `VSFConstructor` は `parser`, `verb_detector`, `verb_dependent_token_identifier`, `vsf_string_constructor` を `@property @abstractmethod` で宣言
  - `VSFFrequencyTableMaker` は抽象プロパティを持たず、具体クラス `BasicVSFFrequencyTableMaker` のみが `@property` を持つ
- **Implications**: 要件 1.3 の指示通り `VSFConstructor` パターン（抽象プロパティあり）に統一する。

### `__init__.py` への公開

- **Context**: `pipeline/__init__.py` に `__all__` があり、新クラスを追加する必要がある
- **Sources Consulted**: `src/vsf_freq_counter/pipeline/__init__.py`
- **Findings**: 全コンポーネントが抽象クラス・具体クラスともに `__all__` で公開されている
- **Implications**: `MultiFileVSFProcessor` と `BasicMultiFileVSFProcessor` を `__all__` に追加する。

## Architecture Pattern Evaluation

| Option | Description | Strengths | Risks / Limitations | Notes |
|--------|-------------|-----------|---------------------|-------|
| 新規ファイル（推奨） | `pipeline/multi_file_vsf_processor.py` を新規作成 | 既存ファイル無影響、単一責務 | ファイル数増加（許容） | plan.md・issue #26 の指示通り |
| 既存ファイルへの追加 | `vsf_frequency_corpus_builder.py` に追加 | ファイル数変化なし | 責務の混在、TODO リファクタリング対象ファイルへの追加リスク | 非推奨 |

## Design Decisions

### Decision: 依存の型注釈を抽象型で受け取る

- **Context**: `__init__` で依存を受け取る際、具体型（例: `TxtFileDocumentLoader`）か抽象型（例: `DocumentLoader`）を使用するかの選択
- **Alternatives Considered**:
  1. 具体型 — 型チェックが明確、ドキュメント性が高い
  2. 抽象型 — 拡張性が高く、依存逆転原則に従う
- **Selected Approach**: 抽象型を使用
- **Rationale**: 既存の `VerbTypeTaggedVSFFrequencyCorpusBuilder` が `VSFConstructor` (抽象型) で `@property` を宣言するパターンに倣う。`BasicMultiFileVSFProcessor` が特定の具体実装に依存しないことで、将来的な構成変更（異なる DocumentLoader 等）に対応可能
- **Trade-offs**: 型安全性はやや緩くなるが（任意の DocumentLoader を渡せる）、設計の一貫性と拡張性を優先
- **Follow-up**: mypy でのチェックにより意図しない型混入を防ぐ

### Decision: progress_callback の呼び出しタイミングをファイル完了後とする

- **Context**: コールバックをファイル処理の開始前に呼ぶか、完了後に呼ぶかの選択
- **Alternatives Considered**:
  1. ファイル処理開始前 — 「処理中」の表示に使える
  2. ファイル処理完了後 — 「完了した件数」をカウントアップする自然な表現
- **Selected Approach**: ファイル処理完了後
- **Rationale**: GUI から見た場合、プログレスバーは「完了した数」をインクリメントする方が自然。`progress_callback(i + 1, total_files, filename)` のシグネチャで `current_index` は 1-origin とする
- **Follow-up**: GUI 実装時（marimo）で `i + 1` の 1-origin が適切かを確認

## Risks & Mitigations

- **Token ライフタイム違反**: `build_verb_construction_token_table` の呼び出し順序を誤ると、`verb.sent.text` 等へのアクセスが無効になる → 設計書・実装コメントで「construct → build は同一 for イテレーション内で必須」と明示
- **空フォルダ処理**: `pd.concat([])` は `ValueError` を投げるため、`.txt` ファイルが0件の場合は concat 前に `FileNotFoundError` を上げる必要がある → 要件 4.2 で明示的にハンドリング
- **大容量フォルダのメモリ**: `token_dfs` にすべての DataFrame を蓄積してから `concat` する設計のため、ファイル数が多い場合にメモリ使用量が増大する → 現時点では研究ツール用途のため許容。将来的にチャンキングが必要になれば別要件として対応

## References

- `src/vsf_freq_counter/pipeline/vsf_constructor.py` — `construct()` 返り値の型定義
- `src/vsf_freq_counter/vsf_frequency_corpus_builder.py` — `item[0]` 展開パターンの先例
- `src/vsf_freq_counter/pipeline/verb_construction_token_table_builder.py` — `@property @abstractmethod` パターンの参照実装
- GitHub issue #26 — クラス設計の元仕様
- `plan.md` — 処理フローとアーキテクチャの元設計
