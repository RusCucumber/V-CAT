# ギャップ分析レポート: verb-construction-token-table-builder

## 1. 現状調査

### 既存アセットの概要

| 対象 | 内容 |
|------|------|
| 配置場所 | `src/vsf_freq_counter/pipeline/` |
| 既存モジュール | `document_loader.py`, `vsf_constructor.py`, `vsf_frequency_table_maker.py`, `vsf_frequency_table_summarizer.py` |
| 共通ユーティリティ | `validate_all_lengths_same` (`vsf_freq_counter.common.value_checker`) |
| エクスポート管理 | `pipeline/__init__.py` が全パブリッククラスを `__all__` で管理 |
| テスト配置 | `tests/test_{module_name}.py` 形式 |

### アーキテクチャパターン（ABCMeta + 具体クラス）

`vsf_frequency_table_maker.py` が本機能の最近接パターンである：

```python
# 抽象クラス（同一ファイル内に定義）
class VSFFrequencyTableMaker(metaclass=ABCMeta):
    @abstractmethod
    def make_vsf_frequency_table(self, verb_list: list[Token], vsf_string_list: list[str|None]) -> pd.DataFrame:
        raise NotImplementedError

# 具体クラス（同一ファイル内に続けて定義）
class BasicVSFFrequencyTableMaker(VSFFrequencyTableMaker):
    def make_vsf_frequency_table(self, ...) -> pd.DataFrame:
        ...
```

### 統合ポイント

- **上流**: `VSFStringConstructor.construct_vsf_string_from_list()` が `list[tuple[str, list[Token]] | tuple[None, None]]` を返す → 本モジュールの入力 `vsf_string` / `vsf_token_list` に変換が必要
- **下流**: `VSFFrequencyTableMaker` 等が本モジュールの出力 DataFrame を受け取る可能性あり
- **エクスポート**: `pipeline/__init__.py` への追加が必要

### テストパターン（既存）

- `spacy.Doc` をモックとして生成し `token.lemma_` をセット
- `pytest.fixture` + `pytest.mark.parametrize` の組み合わせ
- `pd.testing.assert_frame_equal` でカラム・インデックス・値を検証

---

## 2. 要件フィージビリティ分析

### 要件対アセットマップ

| 要件 | 技術的な必要事項 | 既存アセット | ギャップ |
|------|----------------|-------------|----------|
| Req 1: 抽象クラス定義 | `ABCMeta` + `abstractmethod` | `ABCMeta` パターン確立済み | なし |
| Req 2: 具体クラス実装 | `pd.DataFrame` 構築 | `pandas` 導入済み | なし |
| Req 3: `verb` カラム | `Token.lemma_` | spaCy `Token` 属性 | なし |
| Req 3: `construction` カラム | `vsf_string` リストの直接利用 | - | なし |
| Req 3: `tokens` カラム | verb lemma + token texts の文字列表現 | - | **表現形式の決定が必要**（後述） |
| Req 3: `token_ids` カラム | `Token.i`（文内インデックス）の文字列表現 | - | **表現形式の決定が必要** |
| Req 3: `sentence` カラム | `Token.sent.text` | spaCy `Token.sent` プロパティ | なし |
| Req 4: 入力バリデーション | 3リスト長の一致確認 | `validate_all_lengths_same(arg1, arg2, *args)` | なし（3引数対応済み） |
| Req 4: `None` 行除外 | `dropna()` or `None` チェック | `pandas.DataFrame.dropna()` | **型シグネチャとの齟齬あり（後述）** |
| Req 5: ファイル配置 | 新規ファイル作成 | - | 新規作成が必要 |
| Req 5: `__init__.py` 更新 | `__all__` への追加 | `pipeline/__init__.py` | 追加が必要 |

### 要注意ギャップ・制約

#### [要調査] `tokens` / `token_ids` カラムの文字列表現形式

- Issue #17 の例示: `"['have', 'book']"`, `"[1, 3]"`
- Python の `str(list)` がそのまま使えるが、設計フェーズで明示的に決定すべき
- **考慮事項**: CSV 出力時のエスケープ、下流での再パース容易性

#### [制約] `vsf_string` 引数の型: `list[str]` vs `list[str|None]`

- Issue #17 のシグネチャ: `vsf_string: list[str]`（`None` なし）
- しかし上流の `VSFStringConstructor` の出力は `list[tuple[str, list[Token]] | tuple[None, None]]` であり、実際の呼び出しでは `None` が混在する可能性がある
- 既存の `VSFFrequencyTableMaker.make_vsf_frequency_table()` は `list[str|None]` を受け入れ `.dropna()` で除外
- **設計フェーズでの決定事項**: 型を `list[str|None]` に拡張するか、`None` フィルタリングを呼び出し側の責務とするか

#### [制約] `vsf_token_list` の構造

- `VSFStringConstructor` が返す `vsf_token_list` は VSF 構築に採用されたトークンのみ（補助動詞等を除外済み）
- Issue #17 の説明: "list of verb lemma and construction tokens" → verb 自身も `vsf_token_list` に含まれる前提
- `tokens` カラムの構築ロジック: `[verb.lemma_] + [t.text for t in vsf_token_list[i]]` か `[t.lemma_ if t == verb else t.text for t in vsf_token_list[i]]` か

---

## 3. 実装アプローチ選択肢

### Option A: 既存コンポーネントの拡張
**対象**: `vsf_frequency_table_maker.py` に本クラスを追加

- ✅ 新規ファイル不要
- ❌ `VSFFrequencyTableMaker` とは責務が明確に異なる（頻度集計 vs トークン詳細テーブル構築）
- ❌ ファイルサイズが肥大化し、単一責任原則に反する
- **評価**: 不適

### Option B: 新規コンポーネントの作成（推奨）
**対象**: `src/vsf_freq_counter/pipeline/verb_construction_token_table_builder.py` を新規作成

- ✅ 明確な責務分離（トークン詳細情報テーブルの構築）
- ✅ 既存パターン（ABCMeta + 具体クラス）に完全準拠
- ✅ テストの独立性が高い
- ✅ Issue #17 の指定ファイルパスと一致
- ❌ `pipeline/__init__.py` の更新が別途必要
- **評価**: 最適

### Option C: ハイブリッドアプローチ
本機能は単純な新規コンポーネント作成であり、ハイブリッドの必要性なし。

---

## 4. 実装複雑度とリスク評価

| 評価軸 | 評価 | 根拠 |
|--------|------|------|
| **工数** | **S**（1〜3日） | 確立済みパターンの踏襲、pandas 操作は既存コードに類例あり、依存は既存ライブラリのみ |
| **リスク** | **Low** | 新規ファイルのため既存機能への影響なし、spaCy `Token` 属性（`lemma_`, `i`, `sent`）は安定 API、型シグネチャの齟齬は設計フェーズで解決可能 |

---

## 5. 設計フェーズへの推奨事項

### 採用アプローチ
**Option B（新規コンポーネント作成）** を推奨。

### 設計フェーズで解決すべき決定事項

1. **`tokens` / `token_ids` の文字列表現形式**  
   `str(list)` を採用するか、他の形式（JSON 等）にするかを明示
   
2. **`vsf_string` 引数の型シグネチャ**  
   `list[str]`（Issue 仕様）か `list[str|None]`（既存パイプラインとの整合性）かを決定。後者を推奨。

3. **`tokens` カラムの構築ロジック**  
   verb 自身が `vsf_token_list` に含まれる前提か否かを確認し、重複を避ける処理の要否を設計

4. **`pipeline/__init__.py` への追加**  
   `VerbConstructionTokenTableBuilder` と `BasicVerbConstructionTokenTableBuilder` を `__all__` に追加する計画を設計に含める
