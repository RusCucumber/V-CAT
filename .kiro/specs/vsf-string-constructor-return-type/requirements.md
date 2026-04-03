# 要件定義書

## プロジェクト概要（入力）

VsfStringConstructor の返り値に、vsf_token_list: list[Token] を追加する。抽象クラスの返り値を修正し、その変更を具体クラスと依存関係のある他のクラスにも適用する。

**Issue**: [Dev] Return vsf token list by VSFStringConstructor (RusCucumber/vsf-freq-counter#14)

## イントロダクション

本機能は、`VSFStringConstructor` が構築したVSF文字列に加え、その構築過程で採用されたトークンリスト（`vsf_token_list: list[Token]`）を返り値として追加するものである。これにより、呼び出し側がVSF文字列だけでなく、その構成要素となった spaCy `Token` オブジェクトにアクセスできるようになる。

> **変数命名規則の明確化**
> - `vsf_token_list: list[Token]` — 返り値として追加する spaCy `Token` オブジェクトのリスト（auxiliary/adverbial 等を除外した、VSF構築に採用されたトークン）
> - `vsf_label_list: list[str]` — `construct_vsf_string()` 内部で使用する文字列ラベルリスト（`"v"`, `"ncomp"`, `token.dep_` 等）。既存の変数名を維持する

変更対象は以下の3層にわたる。
1. `VSFStringConstructor`（抽象クラス）の返り値型定義
2. `RefinedTAASSCVACStringConstructor` および `VerbTypeTaggedVSFStringConstuctor`（具体クラス）の実装
3. `VSFConstructor` および `VSFFrequencyCorpusBuilder` 系クラス（依存クラス）の対応

## 要件

### 要件 1: VSFStringConstructor 抽象クラスの返り値型変更

**目的**: NLP 研究者として、VSF文字列とともにその構成トークンリストを取得したい。これにより、VSF構築過程のトークン情報を後続処理で利用できる。

#### 受け入れ基準

1. The `VSFStringConstructor` shall define `construct_vsf_string()` with return type `tuple[str, list[Token]] | tuple[None, None]`.
2. The `VSFStringConstructor` shall define `construct_vsf_string_from_list()` with return type `list[tuple[str, list[Token]] | tuple[None, None]]`.
3. The `VSFStringConstructor` shall define `__call__()` with return type consistent with `construct_vsf_string_from_list()`.
4. If VSF構築の条件を満たさない場合、the `VSFStringConstructor` shall return `tuple[None, None]` for `construct_vsf_string()`.
5. The `VSFStringConstructor` shall ensure that the `vsf_token_list` element of the return tuple contains the spaCy `Token` objects that were selected for VSF construction (i.e., `verb_dependent_token_list` excluding auxiliary tokens and other skipped tokens).
6. The `VSFStringConstructor` shall maintain the internal variable name `vsf_label_list` (type `list[str]`) unchanged.

---

### 要件 2: RefinedTAASSCVACStringConstructor の返り値型変更

**目的**: NLP 研究者として、既存の TAASSC 準拠アルゴリズムが新しい返り値型に対応することを保証したい。後続処理の整合性が維持される。

#### 受け入れ基準

1. When `construct_vsf_string()` が呼ばれ、VSF構築条件を満たす場合、the `RefinedTAASSCVACStringConstructor` shall return `tuple[str, list[Token]]` containing the VSF string and the tokens used to construct it.
2. When `construct_vsf_string()` が呼ばれ、VSF構築条件を満たさない場合、the `RefinedTAASSCVACStringConstructor` shall return `tuple[None, None]`.
3. When `construct_vsf_string_from_list()` が呼ばれた場合、the `RefinedTAASSCVACStringConstructor` shall return `list[tuple[str, list[Token]] | tuple[None, None]]` with one entry per verb-token pair.
4. The `RefinedTAASSCVACStringConstructor` shall preserve existing VSF string construction logic (auxiliary skipping, ncomp classification, complement verb tagging).

---

### 要件 3: VerbTypeTaggedVSFStringConstuctor の返り値型変更

**目的**: NLP 研究者として、動詞タイプ付きアルゴリズムが新しい返り値型に対応することを保証したい。両アルゴリズムで一貫したインターフェースを利用できる。

#### 受け入れ基準

1. When `construct_vsf_string()` が呼ばれ、VSF構築条件を満たす場合、the `VerbTypeTaggedVSFStringConstuctor` shall return `tuple[str, list[Token]]` containing the VSF string and the tokens used to construct it.
2. When `construct_vsf_string()` が呼ばれ、VSF構築条件を満たさない場合、the `VerbTypeTaggedVSFStringConstuctor` shall return `tuple[None, None]`.
3. When `construct_vsf_string_from_list()` が呼ばれた場合、the `VerbTypeTaggedVSFStringConstuctor` shall return `list[tuple[str, list[Token]] | tuple[None, None]]` with one entry per verb-token pair.
4. The `VerbTypeTaggedVSFStringConstuctor` shall preserve existing VSF string construction logic (adverbial filtering, bare-infinitive classification, etc.).

---

### 要件 4: VSFConstructor の返り値型変更

**目的**: NLP 研究者として、`VSFConstructor.construct()` がトークンリストを含む拡張された結果を返すことを保証したい。パイプライン全体でトークン情報を受け渡せる。

#### 受け入れ基準

1. The `VSFConstructor` shall define `construct()` with return type `tuple[list[Token], list[tuple[str, list[Token]] | tuple[None, None]]]`.
2. When `construct()` が呼ばれた場合、the `RefinedTAASSCVACConstructor` shall return the verb list and the VSF string/token-list pairs from `vsf_string_constructor`.
3. When `construct()` が呼ばれた場合、the `VerbTypeTaggedVSFConstructor` shall return the verb list and the VSF string/token-list pairs from `vsf_string_constructor`.

---

### 要件 5: VSFFrequencyCorpusBuilder 依存クラスの対応

**目的**: NLP 研究者として、`VSFFrequencyCorpusBuilder` 系クラスが変更後のインターフェースで正常に動作することを保証したい。既存の頻度集計機能が継続して利用できる。

#### 受け入れ基準

1. When `create_vsf_frequency_corpus()` が呼ばれた場合、the `RefinedTAASSCVACFrequencyCorpusBuilder` shall correctly unpack the updated return value of `vsf_constructor.construct()` and pass the VSF string list to `vsf_frequency_table_maker`.
2. When `create_vsf_frequency_corpus()` が呼ばれた場合、the `VerbTypeTaggedVSFFrequencyCorpusBuilder` shall correctly unpack the updated return value of `vsf_constructor.construct()` and pass the VSF string list to `vsf_frequency_table_maker`.
3. The `VSFFrequencyCorpusBuilder` subclasses shall maintain backward-compatible behavior of `create_vsf_frequency_corpus()` (returning `pd.DataFrame`).

---

### 要件 6: 型安全性とテスト

**目的**: 開発者として、変更後のコードが mypy の型チェックをパスし、既存テストが引き続き通過することを保証したい。コード品質と信頼性を維持できる。

#### 受け入れ基準

1. The `VSFStringConstructor` and all subclasses shall pass mypy type checking with the updated return type annotations.
2. The `VSFConstructor` and all subclasses shall pass mypy type checking with the updated return type annotations.
3. When 既存のテストが実行された場合、the test suite shall pass without regression for modules affected by this change.
4. The `VSFStringConstructor` subclasses shall include or update unit tests to verify that the returned `list[Token]` contains the expected tokens for a given verb and verb_dependent_token_list input.
