# 技術設計書: VSFStringConstructor 返り値型変更

## 概要

本機能は、`VSFStringConstructor` が構築するVSF文字列に加え、その構築過程で採用されたトークンリスト（`vsf_token_list: list[Token]`）を返り値として追加するものである。NLP研究者が、VSF文字列だけでなくその構成要素である spaCy `Token` オブジェクトに直接アクセスできるようになる。

**対象ユーザー**: NLP研究者および開発者が、コーパス解析パイプラインの出力として `Token` レベルの情報を利用する。

**影響範囲**: 変更は3層にわたる。`VSFStringConstructor`（抽象クラス）の返り値型定義、具体クラス（`RefinedTAASSCVACStringConstructor`、`VerbTypeTaggedVSFStringConstuctor`）の実装、および依存クラス（`VSFConstructor`、`VSFFrequencyCorpusBuilder` 系）のアダプテーションである。

### Goals

- `construct_vsf_string()` の返り値に `list[Token]`（VSF構築に採用されたトークン）を追加する
- 3層すべてで mypy 型チェックを通過させる
- `VSFFrequencyCorpusBuilder` の公開インターフェース（`create_vsf_frequency_corpus()` → `pd.DataFrame`）を維持する

### Non-Goals

- `VSFFrequencyTableMaker` のインターフェース変更
- GUI（`app.py`）への影響対応
- 新規VSF構築アルゴリズムの追加

---

## 要件トレーサビリティ

| 要件 | サマリー | コンポーネント | インターフェース |
|------|---------|--------------|----------------|
| 1.1–1.6 | `VSFStringConstructor` 抽象クラスの返り値型変更 | `VSFStringConstructor` | `construct_vsf_string()`, `construct_vsf_string_from_list()`, `__call__()` |
| 2.1–2.4 | `RefinedTAASSCVACStringConstructor` の実装更新 | `RefinedTAASSCVACStringConstructor` | `construct_vsf_string()`, `construct_vsf_string_from_list()` |
| 3.1–3.4 | `VerbTypeTaggedVSFStringConstuctor` の実装更新 | `VerbTypeTaggedVSFStringConstuctor` | `construct_vsf_string()`, `construct_vsf_string_from_list()` |
| 4.1–4.3 | `VSFConstructor.construct()` の返り値型変更 | `VSFConstructor`, `RefinedTAASSCVACConstructor`, `VerbTypeTaggedVSFConstructor` | `construct()` |
| 5.1–5.3 | `VSFFrequencyCorpusBuilder` 系クラスのアダプテーション | `RefinedTAASSCVACFrequencyCorpusBuilder`, `VerbTypeTaggedVSFFrequencyCorpusBuilder` | `create_vsf_frequency_corpus()` |
| 6.1–6.4 | 型安全性・テスト | 全コンポーネント | mypy, pytest |

---

## アーキテクチャ

### 既存アーキテクチャ分析

既存システムは ABCMeta ベースのレイヤードアーキテクチャを採用している。

- **パターン**: 抽象クラス（`ABCMeta`）で契約を定義し、具体クラスが実装を提供する。`__call__` を主メソッドのエイリアスとして実装する callable 設計。
- **依存方向**: `VSFFrequencyCorpusBuilder` → `VSFConstructor` → `VSFStringConstructor`
- **制約**: インポートは絶対パスを使用。プロパティ（`@property`）経由でサブコンポーネントにアクセスする。

### アーキテクチャパターン & バウンダリーマップ

**採用パターン**: インターフェース進化（Interface Evolution）。抽象クラスの返り値型を変更し、具体クラスと依存クラスをカスケード的に更新する。`VSFFrequencyTableMaker` のインターフェースは変更せず、境界での型変換（アンパック）を `VSFFrequencyCorpusBuilder` 内に局所化する。

```mermaid
graph TB
    subgraph VSFStringConstructorLayer
        Abstract["VSFStringConstructor (abstract)"]
        Refined["RefinedTAASSCVACStringConstructor"]
        VerbTagged["VerbTypeTaggedVSFStringConstuctor"]
    end

    subgraph VSFConstructorLayer
        ConstructorAbstract["VSFConstructor (abstract)"]
        RefinedConstructor["RefinedTAASSCVACConstructor"]
        VerbTaggedConstructor["VerbTypeTaggedVSFConstructor"]
    end

    subgraph CorpusBuilderLayer
        BuilderAbstract["VSFFrequencyCorpusBuilder (abstract)"]
        RefinedBuilder["RefinedTAASSCVACFrequencyCorpusBuilder"]
        VerbTaggedBuilder["VerbTypeTaggedVSFFrequencyCorpusBuilder"]
    end

    FreqTableMaker["VSFFrequencyTableMaker (変更なし)"]

    Abstract --> Refined
    Abstract --> VerbTagged
    ConstructorAbstract --> RefinedConstructor
    ConstructorAbstract --> VerbTaggedConstructor
    RefinedConstructor --> Refined
    VerbTaggedConstructor --> VerbTagged
    BuilderAbstract --> RefinedBuilder
    BuilderAbstract --> VerbTaggedBuilder
    RefinedBuilder --> RefinedConstructor
    VerbTaggedBuilder --> VerbTaggedConstructor
    RefinedBuilder --> FreqTableMaker
    VerbTaggedBuilder --> FreqTableMaker
```

**ステアリング準拠**: 既存の「ABCMeta + 具体クラス」パターン、callable 設計、絶対インポートをすべて維持する。

### テクノロジースタック

| レイヤー | 選択/バージョン | 本機能での役割 | 備考 |
|---------|--------------|--------------|------|
| 言語 | Python 3.11.9 | `tuple[X, Y] \| tuple[None, None]` 記法（PEP 604） | バージョン固定済み |
| NLPフレームワーク | spaCy 3.5.x | `Token` 型を返り値に追加 | 既存依存 |
| 型チェック | mypy 1.16+ | 全変更対象クラスの型検証 | `ignore_missing_imports = true` |
| テスト | pytest + pytest-mock | 返り値型・内容の単体テスト | 既存テストのリグレッション確認 |

---

## システムフロー

### construct_vsf_string() の処理フロー

```mermaid
flowchart TD
    Start([construct_vsf_string 呼び出し]) --> Validate[入力バリデーション]
    Validate --> Eligible{VSF構築条件を満たすか}
    Eligible -- No --> ReturnNone["return tuple[None, None]"]
    Eligible -- Yes --> Loop[verb_dependent_token_list をループ]
    Loop --> IsVerb{token == verb ?}
    IsVerb -- Yes --> AddVerbLabel[vsf_label_list に verb ラベルを追加\nvsf_token_list に verb を追加]
    AddVerbLabel --> NextToken{次のトークン}
    IsVerb -- No --> IsAux{is_auxiliary_token ?}
    IsAux -- Yes --> SkipToken[スキップ]
    SkipToken --> NextToken
    IsAux -- No --> IsAdv{is_adverbial ?\nVerbTypeTagged のみ}
    IsAdv -- Yes --> SkipToken
    IsAdv -- No --> AddToken[vsf_label_list にラベルを追加\nvsf_token_list にトークンを追加]
    AddToken --> NextToken
    NextToken -- 次がある --> IsVerb
    NextToken -- なし --> Build[vsf_string を構築]
    Build --> ReturnTuple["return tuple[str, list[Token]]"]
```

**設計判断**: `vsf_token_list` は `vsf_label_list` と並行して構築する。スキップ条件（auxiliary / adverbial）は既存ロジックを変更せず、追加の `vsf_token_list` への追加/非追加のみを制御する。

---

## コンポーネントとインターフェース

### コンポーネントサマリー

| コンポーネント | レイヤー | 意図 | 要件カバレッジ | 主な依存 |
|-------------|---------|------|--------------|---------|
| `VSFStringConstructor` | VSFStringConstructor 抽象 | 返り値型の契約定義 | 1.1–1.6 | spaCy Token (P0) |
| `RefinedTAASSCVACStringConstructor` | VSFStringConstructor 具体 | TAASSC準拠アルゴリズムの実装更新 | 2.1–2.4 | `VSFStringConstructor` (P0) |
| `VerbTypeTaggedVSFStringConstuctor` | VSFStringConstructor 具体 | 動詞タイプ付きアルゴリズムの実装更新 | 3.1–3.4 | `VSFStringConstructor` (P0) |
| `VSFConstructor` | VSFConstructor 抽象 | `construct()` 返り値型の契約更新 | 4.1 | `VSFStringConstructor` (P0) |
| `RefinedTAASSCVACConstructor` | VSFConstructor 具体 | `construct()` 実装更新 | 4.2 | `RefinedTAASSCVACStringConstructor` (P0) |
| `VerbTypeTaggedVSFConstructor` | VSFConstructor 具体 | `construct()` 実装更新 | 4.3 | `VerbTypeTaggedVSFStringConstuctor` (P0) |
| `RefinedTAASSCVACFrequencyCorpusBuilder` | CorpusBuilder 具体 | 新返り値のアンパック処理 | 5.1, 5.3 | `RefinedTAASSCVACConstructor` (P0) |
| `VerbTypeTaggedVSFFrequencyCorpusBuilder` | CorpusBuilder 具体 | 新返り値のアンパック処理 | 5.2, 5.3 | `VerbTypeTaggedVSFConstructor` (P0) |

---

### VSFStringConstructor レイヤー

#### VSFStringConstructor（抽象クラス）

| フィールド | 詳細 |
|-----------|------|
| 意図 | `construct_vsf_string()` / `construct_vsf_string_from_list()` の返り値型契約を定義する |
| 要件 | 1.1, 1.2, 1.3, 1.4, 1.5, 1.6 |

**責務と制約**
- `construct_vsf_string()` の返り値型を `tuple[str, list[Token]] | tuple[None, None]` として定義する
- `construct_vsf_string_from_list()` の返り値型を `list[tuple[str, list[Token]] | tuple[None, None]]` として定義する
- `__call__()` は `construct_vsf_string_from_list()` への委譲として同一の返り値型を持つ
- 内部変数名 `vsf_label_list`（`list[str]`）は変更しない（要件 1.6）

**依存関係**
- 外部: `spacy.tokens.Token` — 返り値のトークン型（P0）

**コントラクト**: サービス [x]

##### サービスインターフェース

```python
class VSFStringConstructor(metaclass=ABCMeta):
    @abstractmethod
    def construct_vsf_string(
        self,
        verb: Token,
        verb_dependent_token_list: list[Token]
    ) -> tuple[str, list[Token]] | tuple[None, None]:
        raise NotImplementedError

    @abstractmethod
    def construct_vsf_string_from_list(
        self,
        verb_list: list[Token],
        verb_dependent_tokens_list: list[list[Token]]
    ) -> list[tuple[str, list[Token]] | tuple[None, None]]:
        raise NotImplementedError

    def __call__(
        self,
        verb_list: list[Token],
        verb_dependent_tokens_list: list[list[Token]]
    ) -> list[tuple[str, list[Token]] | tuple[None, None]]:
        return self.construct_vsf_string_from_list(verb_list, verb_dependent_tokens_list)
```

- **事前条件**: `verb` は `verb_dependent_token_list` に含まれる。`verb_list` と `verb_dependent_tokens_list` の長さが等しい。
- **事後条件**: VSF構築条件を満たす場合、`tuple[str, list[Token]]` を返す。満たさない場合、`tuple[None, None]` を返す。
- **不変条件**: `vsf_label_list`（内部変数）は変更しない。

---

#### RefinedTAASSCVACStringConstructor

| フィールド | 詳細 |
|-----------|------|
| 意図 | TAASSC準拠のVSF構築アルゴリズムを新しい返り値型に対応させる |
| 要件 | 2.1, 2.2, 2.3, 2.4 |

**責務と制約**
- `construct_vsf_string()` 内で `vsf_label_list` と並行して `vsf_token_list` を構築する
- スキップ条件: `is_auxiliary_token()` が True のトークンは `vsf_token_list` に追加しない
- 既存のVSF文字列構築ロジック（auxiliary スキップ、ncomp 分類、補語動詞タグ付け）は変更しない（要件 2.4）
- `construct_vsf_string_from_list()` は各ペアに対して `construct_vsf_string()` を呼び出してリストとして返す

**コントラクト**: サービス [x]

##### サービスインターフェース

```python
class RefinedTAASSCVACStringConstructor(VSFStringConstructor):
    def construct_vsf_string(
        self,
        verb: Token,
        verb_dependent_token_list: list[Token]
    ) -> tuple[str, list[Token]] | tuple[None, None]:
        ...

    def construct_vsf_string_from_list(
        self,
        verb_list: list[Token],
        verb_dependent_tokens_list: list[list[Token]]
    ) -> list[tuple[str, list[Token]] | tuple[None, None]]:
        ...
```

**実装注意事項**
- 統合: `vsf_label_list` の構築ループ内で `vsf_token_list` への追加/非追加を制御する。`is_auxiliary_token()` が True の場合は `continue` で両方スキップする。
- リスク: `vsf_token_list` の要素順序が `vsf_label_list` と一致することを単体テストで検証する（要件 6.4）。

---

#### VerbTypeTaggedVSFStringConstuctor

| フィールド | 詳細 |
|-----------|------|
| 意図 | 動詞タイプ付きVSF構築アルゴリズムを新しい返り値型に対応させる |
| 要件 | 3.1, 3.2, 3.3, 3.4 |

**責務と制約**
- `construct_vsf_string()` 内で `vsf_label_list` と並行して `vsf_token_list` を構築する
- スキップ条件: `is_auxiliary_token()` または `is_adverbial()` が True のトークンは `vsf_token_list` に追加しない
- 既存のVSF文字列構築ロジック（adverbial フィルタリング、bare-infinitive 分類等）は変更しない（要件 3.4）

**コントラクト**: サービス [x]

##### サービスインターフェース

```python
class VerbTypeTaggedVSFStringConstuctor(VSFStringConstructor):
    def construct_vsf_string(
        self,
        verb: Token,
        verb_dependent_token_list: list[Token]
    ) -> tuple[str, list[Token]] | tuple[None, None]:
        ...

    def construct_vsf_string_from_list(
        self,
        verb_list: list[Token],
        verb_dependent_tokens_list: list[list[Token]]
    ) -> list[tuple[str, list[Token]] | tuple[None, None]]:
        ...
```

**実装注意事項**
- 統合: `RefinedTAASSCVACStringConstructor` と同様のパターンで実装するが、`is_adverbial()` のスキップも `vsf_token_list` に反映させる。

---

### VSFConstructor レイヤー

#### VSFConstructor（抽象クラス）

| フィールド | 詳細 |
|-----------|------|
| 意図 | `construct()` の返り値型を新しい `VSFStringConstructor` 出力に対応させる |
| 要件 | 4.1 |

**コントラクト**: サービス [x]

##### サービスインターフェース

```python
class VSFConstructor(metaclass=ABCMeta):
    @abstractmethod
    def construct(
        self,
        doc: str
    ) -> tuple[list[Token], list[tuple[str, list[Token]] | tuple[None, None]]]:
        raise NotImplementedError
```

---

#### RefinedTAASSCVACConstructor / VerbTypeTaggedVSFConstructor

| フィールド | 詳細 |
|-----------|------|
| 意図 | `construct()` の返り値型注釈を更新し、`vsf_string_constructor` の新しい返り値をそのまま返す |
| 要件 | 4.2, 4.3 |

**コントラクト**: サービス [x]

##### サービスインターフェース

```python
class RefinedTAASSCVACConstructor(VSFConstructor):
    def construct(
        self,
        doc: str
    ) -> tuple[list[Token], list[tuple[str, list[Token]] | tuple[None, None]]]:
        doc_parsed = self.parser(doc)
        verb_list = self.verb_detector(doc_parsed)
        verb_dependent_tokens_list = self._verb_dependent_token_identifier(verb_list)
        vsf_token_list = self.vsf_string_constructor(verb_list, verb_dependent_tokens_list)
        return verb_list, vsf_token_list
```

**実装注意事項**
- 本体ロジックの変更は返り値変数名の更新のみ（`vsf_string_list` → `vsf_token_list` は任意、型注釈の更新が必須）。

---

### VSFFrequencyCorpusBuilder レイヤー

#### RefinedTAASSCVACFrequencyCorpusBuilder / VerbTypeTaggedVSFFrequencyCorpusBuilder

| フィールド | 詳細 |
|-----------|------|
| 意図 | `construct()` の新しい返り値をアンパックし、VSF文字列リストを `vsf_frequency_table_maker` に渡す |
| 要件 | 5.1, 5.2, 5.3 |

**責務と制約**
- `create_vsf_frequency_corpus()` の返り値 `pd.DataFrame` は変更しない（要件 5.3）
- `VSFFrequencyTableMaker.make_vsf_frequency_table()` は `list[str|None]` を受け取るため、`vsf_string_list` を抽出して渡す

**コントラクト**: サービス [x]

##### サービスインターフェース

```python
class RefinedTAASSCVACFrequencyCorpusBuilder(VSFFrequencyCorpusBuilder):
    def create_vsf_frequency_corpus(self, doc: str) -> pd.DataFrame:
        verb_list, vsf_result_list = self.vsf_constructor.construct(doc)
        vsf_string_list: list[str | None] = [item[0] for item in vsf_result_list]
        df_vsf_frequency_table = self.vsf_frequency_table_maker.make_vsf_frequency_table(
            verb_list, vsf_string_list
        )
        return df_vsf_frequency_table
```

**実装注意事項**
- 統合: `item[0]` は `str | None` であることが保証される（`tuple[str, list[Token]]` の場合は `str`、`tuple[None, None]` の場合は `None`）。
- リスク: mypy が `item[0]` の型推論を `str | None` と認識するか確認が必要。必要であれば型ガードを追加する。

---

## データモデル

### ドメインモデル（型の変化）

本機能のデータモデル変更は型シグネチャの進化として表現される。

**変更前**:
```
construct_vsf_string() → str | None
construct_vsf_string_from_list() → list[str | None]
VSFConstructor.construct() → tuple[list[Token], list[str | None]]
```

**変更後**:
```
construct_vsf_string() → tuple[str, list[Token]] | tuple[None, None]
construct_vsf_string_from_list() → list[tuple[str, list[Token]] | tuple[None, None]]
VSFConstructor.construct() → tuple[list[Token], list[tuple[str, list[Token]] | tuple[None, None]]]
```

**`vsf_token_list` の意味的定義**:
- `verb_dependent_token_list` のうち、auxiliary でない（`RefinedTAASSCVACStringConstructor`）かつ adverbial でない（`VerbTypeTaggedVSFStringConstuctor` のみ）トークンのリスト
- 動詞本体（`verb`）を必ず含む
- `vsf_label_list` と1対1対応する（インデックスが一致する）

---

## エラーハンドリング

### エラー戦略

既存のバリデーション（`validate_verb_and_verb_dependent_token_list_pair`）はそのまま維持する。VSF構築条件を満たさない場合の `tuple[None, None]` 返却は、既存の `None` 返却と同じ「fail-gracefully」パターンを踏襲する。

### エラーカテゴリ

| カテゴリ | 条件 | 対応 |
|---------|------|------|
| ValueError | `verb` が `verb_dependent_token_list` に含まれない | 既存バリデーションで検出・例外送出 |
| ValueError | `verb_list` と `verb_dependent_tokens_list` の長さ不一致 | `validate_all_lengths_same()` で検出・例外送出 |
| 正常ケース（条件不満足） | VSF構築条件を満たさない | `tuple[None, None]` を返す（例外ではない） |

---

## テスト戦略

### 単体テスト

- **`construct_vsf_string()` 返り値型の検証**: 条件を満たすケースで `tuple[str, list[Token]]` が返ること、満たさないケースで `tuple[None, None]` が返ること（要件 2.1, 2.2, 3.1, 3.2）
- **`vsf_token_list` の内容検証**: 既知の入力トークンセットに対して、期待されるトークンが `vsf_token_list` に含まれ、スキップされるトークンが含まれないこと（要件 6.4）
- **`vsf_label_list` と `vsf_token_list` の対応**: インデックスが一致していること

### 統合テスト

- **`test_vsf_constructor.py` の更新**: `construct()` の返り値フォーマット変更に合わせて、期待値の定義と検証ロジックを更新する（要件 6.3）
- **`test_vsf_frequency_corpus_builder.py` の確認**: `create_vsf_frequency_corpus()` が `pd.DataFrame` を返し続けることを確認する（要件 5.3）

### 型チェック

- `uv run mypy src/` で変更対象ファイルの型エラーがゼロであることを確認（要件 6.1, 6.2）
