# Gap Analysis: multi-file-vsf-processor

## 1. 現状調査

### 既存アセット

| カテゴリ | ファイル | 再利用可否 |
|----------|---------|-----------|
| 文書ローダー抽象 | `src/vsf_freq_counter/pipeline/document_loader.py` → `DocumentLoader` | ✅ 型注釈に使用 |
| 文書ローダー具体 | 同上 → `TxtFileDocumentLoader` | ✅ 依存注入で使用 |
| VSF 構築抽象 | `src/vsf_freq_counter/pipeline/vsf_constructor.py` → `VSFConstructor` | ✅ 型注釈に使用 |
| VSF 構築具体 | 同上 → `VerbTypeTaggedVSFConstructor` | ✅ 依存注入で使用 |
| トークンテーブル抽象 | `src/vsf_freq_counter/pipeline/verb_construction_token_table_builder.py` → `VerbConstructionTokenTableBuilder` | ✅ 型注釈に使用 |
| トークンテーブル具体 | 同上 → `BasicVerbConstructionTokenTableBuilder` | ✅ 依存注入で使用 |
| 頻度テーブル作成抽象 | `src/vsf_freq_counter/pipeline/vsf_frequency_table_maker.py` → `VSFFrequencyTableMaker` | ✅ 型注釈に使用 |
| 頻度テーブル作成具体 | 同上 → `BasicVSFFrequencyTableMaker` | ✅ 依存注入で使用 |
| 頻度テーブル集約抽象 | `src/vsf_freq_counter/pipeline/vsf_frequency_table_summarizer.py` → `VSFFrequencyTableSummarizer` | ✅ 型注釈に使用 |
| 頻度テーブル集約具体 | 同上 → `BasicVSFFrequencyTableSummarizer` | ✅ 依存注入で使用 |
| パイプライン公開 `__init__` | `src/vsf_freq_counter/pipeline/__init__.py` | ✅ 新クラスを `__all__` に追加 |
| 上位ファサード | `src/vsf_freq_counter/vsf_frequency_corpus_builder.py` | 参考のみ（別責務） |

### コードパターン

- **ABCMeta パターン**: 全パイプラインモジュールで「抽象クラス → 具体クラス（同一ファイル）」の2層構造。
- **依存注入**: 具体クラスの `__init__` で受け取り、`@property` で外部公開。
- **`@property` 型注釈**: 抽象クラスで `@abstractmethod` + `@property` の組み合わせを使うケース（`VSFConstructor`）と、抽象クラスには定義せず具体クラスのみに `@property` を持たせるケース（`VSFFrequencyTableMaker`, `VSFFrequencyTableSummarizer`）の2パターンが混在している。
- **テスト**: `pytest` + `unittest.mock`。`scope="module"` のフィクスチャで spaCy モデルのロードを1回に絞る。

### `VSFConstructor.construct()` の返り値の型

```python
tuple[list[Token], list[tuple[str, list[Token]] | tuple[None, None]]]
```

- `vsf_result_list[i][0]` → `str | None`（VSF 文字列）
- `vsf_result_list[i][1]` → `list[Token] | None`（構成トークン）

`VerbConstructionTokenTableBuilder.build_verb_construction_token_table()` のシグネチャ:
```python
def build_verb_construction_token_table(
    self,
    verb_list: list[Token],
    vsf_string: list[str | None],
    vsf_token_list: list[list[Token] | None],
) -> pd.DataFrame
```

よって plan.md のフローは `item[0]`, `item[1]` で展開すれば既存インターフェースに整合する。

---

## 2. 要件実現可能性分析

### 要件 → 技術要素のマッピング

| 要件 | 技術要素 | 状態 |
|------|---------|------|
| Req 1: 抽象クラス定義 | `ABCMeta`, `@abstractmethod` | ✅ 既存パターンで実装可能 |
| Req 2-1: 依存注入 `__init__` | 型注釈は全て `pipeline/__init__` からインポート可 | ✅ |
| Req 2-2: `@property` 公開 | 既存パターン踏襲 | ✅ |
| Req 2-3: `.txt` ファイル一覧取得 | `Path.glob("*.txt")` または `os.listdir` | ✅ 標準ライブラリのみ |
| Req 2-4: `load_document()` 呼び出し | `DocumentLoader.load_document()` → `list[str]` | ✅ |
| Req 2-5: Token 有効期間内の変換 | `build_verb_construction_token_table` を即座に呼ぶ実装順序で対応 | ✅ 設計上の制約として明示が必要 |
| Req 2-7: `pd.concat` + `summarize` | `pandas.concat`, `summarize_vsf_frequency_table` 既存実装 | ✅ |
| Req 3: 進捗コールバック | `Callable[[int, int, str], None]` 標準型ヒント | ✅ |
| Req 4: エラーハンドリング | `FileNotFoundError` + `Path.exists()` | ✅ |
| Req 5: テスト | `pytest`, `unittest.mock`, 既存パターン | ✅ |

**不明点（Research Needed）**:
- spaCy `Token` オブジェクトは親 `Doc` が GC されると無効化される。`build_verb_construction_token_table` が文字列変換を完了するまで `doc_parsed` の参照が残るかどうかは、`EnUdL1CombinedTrfParser.__call__` の実装に依存する。設計フェーズで確認を推奨。
- `BasicVSFFrequencyTableMaker` は `min_frequency=None` 推奨（plan.md）だが、要件文書での記述が省略されている。設計時に `__init__` シグネチャの推奨デフォルト値として明示する。

---

## 3. 実装アプローチの評価

### Option A: 既存ファイルへの追加（不採用）

`vsf_frequency_corpus_builder.py` にフォルダ処理ロジックを追加する。

- ❌ 責務の混在（単一 doc 処理 vs マルチファイル処理）
- ❌ `vsf_frequency_corpus_builder.py` には TODO コメントが残っており、将来リファクタリング予定のファイルへの追加はリスク
- ❌ 既存 `VSFFrequencyCorpusBuilder` は `create_vsf_frequency_corpus(doc: str)` のシグネチャで、マルチファイルの責務と非整合

### Option B: 新規ファイル作成（推奨）✅

`src/vsf_freq_counter/pipeline/multi_file_vsf_processor.py` を新規作成し、`MultiFileVSFProcessor`（抽象）+ `BasicMultiFileVSFProcessor`（具体）を定義する。

- ✅ 既存ファイルへの影響ゼロ
- ✅ 単一責務：フォルダスキャン + マルチファイルオーケストレーション
- ✅ プロジェクトの命名・配置規約に完全準拠
- ✅ `pipeline/__init__.py` への追加のみで公開可能
- ❌ ファイル数が1増える（許容範囲）

### Option C: ハイブリッド（不要）

新機能の追加のみであり、既存コードの修正は `__init__.py` のみ。ハイブリッドアプローチを取る理由なし。

---

## 4. 複雑性とリスク評価

| 軸 | 評価 | 根拠 |
|----|------|------|
| **工数** | **S (1〜3 days)** | 全依存コンポーネントが実装済み。新規実装はオーケストレーションロジックのみ。 |
| **リスク** | **Low** | 確立されたパターンの踏襲。唯一の注意点は Token ライフタイム（既に plan.md で対策済み）。 |

---

## 5. 設計フェーズへの推奨事項

### 採用アプローチ

**Option B（新規ファイル作成）** を推奨。

### 主要設計決定事項

1. **抽象クラスの `@property` 宣言**: `VSFConstructor` のように抽象クラスにも `@abstractmethod @property` を持たせるか、`VSFFrequencyTableMaker` のように具体クラスのみに持たせるか → プロジェクト内で統一する機会。
2. **`__init__` シグネチャの型**: 依存を抽象型（`DocumentLoader`, `VSFConstructor` など）で受け取るか、具体型（`TxtFileDocumentLoader`, `VerbTypeTaggedVSFConstructor`）で受け取るか → 抽象型推奨（拡張性）。
3. **Token ライフタイム**: `construct()` → `build_verb_construction_token_table()` の呼び出し順序を実装上の不変条件としてコメントで明示する。

### 引き継ぎ Research Items

- `EnUdL1CombinedTrfParser.__call__` 内で `doc_parsed` の参照がいつ解放されるかを確認（Token ライフタイム保証）。
- `BasicVSFFrequencyTableMaker(min_frequency=None)` をデフォルトにすることの副作用（全件 DataFrame のメモリ使用量）をドキュメント化。
