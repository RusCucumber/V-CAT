# リサーチ・設計判断ログ

---
**目的**: 設計フェーズにおける調査結果、アーキテクチャ検討、判断根拠を記録する。

---

## サマリー

- **フィーチャー**: `vsf-string-constructor-return-type`
- **ディスカバリースコープ**: Extension（既存システムへの拡張）
- **主要所見**:
  - 返り値型変更は3層（`VSFStringConstructor` → `VSFConstructor` → `VSFFrequencyCorpusBuilder`）にわたるが、各層のインターフェースは明確に分離されており、下位互換性を保ちながら段階的に修正できる
  - `vsf_token_list` に含めるべきトークンは、ループ内で `vsf_label_list` に追加されたトークン（auxiliary / adverbial としてスキップされたものを除く）と一致する
  - `VSFFrequencyTableMaker.make_vsf_frequency_table()` の引数 `vsf_string_list: list[str|None]` は変更不要。`VSFFrequencyCorpusBuilder` 側でタプルから文字列のみ抽出することで後方互換性を維持できる

---

## リサーチログ

### vsf_token_list の内容定義

- **コンテキスト**: 要件 1.5 が「auxiliary token および他のスキップされたトークンを除いた、VSF構築に採用されたトークン」と定義している。コードを読んで何が「採用」されるかを確認した。
- **調査対象ファイル**: `src/vsf_freq_counter/pipeline/vsf_constructor_modules/vsf_string_constructor.py`
- **所見**:
  - `RefinedTAASSCVACStringConstructor.construct_vsf_string()` では、`is_auxiliary_token()` が True のトークンのみスキップ
  - `VerbTypeTaggedVSFStringConstuctor.construct_vsf_string()` では、`is_auxiliary_token()` と `is_adverbial()` が True のトークンをスキップ
  - 動詞本体（`token == verb`）は常に `vsf_label_list` に追加される → `vsf_token_list` にも含める
  - `vsf_label_list` に追加されるトークン == `vsf_token_list` に含めるトークンと1対1対応
- **示唆**: `vsf_label_list` と並行して `vsf_token_list` を構築するループパターンが自然かつ安全

### VSFFrequencyCorpusBuilder の後方互換性

- **コンテキスト**: `make_vsf_frequency_table(verb_list, vsf_string_list: list[str|None])` の引数シグネチャを変えずに済むか調査
- **調査対象ファイル**: `src/vsf_freq_counter/pipeline/vsf_frequency_table_maker.py`, `src/vsf_freq_counter/vsf_frequency_corpus_builder.py`
- **所見**:
  - `make_vsf_frequency_table` は `list[str|None]` を受け取るシグネチャを維持したまま変更不要
  - `create_vsf_frequency_corpus()` 内で `vsf_constructor.construct()` の新しい返り値から `vsf_string_list` を抽出する処理を追加すれば十分
  - 抽出式: `vsf_string_list = [item[0] for item in vsf_result_list]`（型は `list[str | None]`）
- **示唆**: `VSFFrequencyTableMaker` およびその具体クラスは変更範囲外

### 既存テストへの影響

- **コンテキスト**: 要件 6.3, 6.4 に基づき、既存テストのリグレッションリスクを評価
- **調査対象ファイル**: `tests/test_vsf_constructor.py`, `tests/test_vsf_string_constructor.py`, `tests/test_vac_string_constructor.py`, `tests/test_vsf_frequency_corpus_builder.py`
- **所見**:
  - `test_vsf_constructor.py` は `vsf_string_list_result` を文字列リストとして検証している → `construct()` の返り値型変更に伴い、`vsf_string_list_result` の期待値と比較ロジックも更新が必要
  - `test_vsf_string_constructor.py` はメソッド単体テスト中心（`is_auxiliary_token` 等）で、`construct_vsf_string()` の戻り値を直接検証するテストは未実装（要件 6.4 で追加が求められている）
- **示唆**: 影響テストは限定的。`test_vsf_constructor.py` の期待値定義、`test_vsf_frequency_corpus_builder.py` のアンパック箇所の更新が主な作業

---

## アーキテクチャパターン評価

| オプション | 説明 | 強み | リスク/制約 | 備考 |
|-----------|------|------|-------------|------|
| 返り値をタプルに拡張 | `str\|None` → `tuple[str, list[Token]] \| tuple[None, None]` | 1対のデータ（文字列+トークン）を不可分に保持できる | 下流でのアンパック処理が必要 | 要件定義と一致；既存パターンとの整合性高 |
| 別メソッドを追加 | `construct_vsf_string_with_tokens()` を新設 | 既存インターフェースを完全維持 | 抽象クラスのメソッド数増加、実装の重複リスク | 不採用：要件は既存メソッドの変更を明示的に指定 |
| dataclass/namedtuple を返す | `VSFResult` 型を新設 | 型安全性が高い | 新規型の導入コスト；既存パターンと異なる | 不採用：既存コードはタプル返り値パターンを使用しており、過剰な設計変更になる |

---

## 設計判断

### 判断: `tuple[str, list[Token]] | tuple[None, None]` を返り値型とする

- **コンテキスト**: 「VSF文字列が構築できない場合」と「できる場合」を型レベルで明確に区別する必要がある
- **検討した代替案**:
  1. `tuple[str | None, list[Token] | None]` — `(str, None)` や `(None, list)` の不正な組み合わせを許容してしまう
  2. `tuple[str, list[Token]] | None` — `None` と `tuple[None, None]` の整合性が崩れる
- **採用アプローチ**: `tuple[str, list[Token]] | tuple[None, None]`
- **根拠**: 成功ケースと失敗ケースを完全に型で表現し、呼び出し側がアンパック時に安全に検査できる
- **トレードオフ**: 下流でのアンパック処理が `if vsf_string is not None` の条件検査を必要とするが、既存の `list[str|None]` パターンと一貫している
- **フォローアップ**: mypy の strict モードで全ファイルの型チェックが通過することを確認

### 判断: VSFFrequencyTableMaker のシグネチャを変更しない

- **コンテキスト**: `make_vsf_frequency_table` は `vsf_string_list: list[str|None]` を受け取る。新しい返り値型の影響を吸収する場所を決定する必要がある
- **採用アプローチ**: `VSFFrequencyCorpusBuilder.create_vsf_frequency_corpus()` 内でアンパック処理を実施
- **根拠**: `VSFFrequencyTableMaker` は独立したコンポーネントであり、その責務はVSF文字列の頻度集計。トークンリストは関与しない。変更を最小限に抑える
- **トレードオフ**: `create_vsf_frequency_corpus()` にアンパックロジックが追加されるが、1行の内包表記で完結する

---

## リスクと緩和策

- `vsf_token_list` の順序保証 — `vsf_label_list` と並行して構築するため順序は一致する。実装時に確認すること
- 型エラーの波及 — 3層にわたる変更のため、mypy を早期に実行して型エラーの漏れを検出する
- `test_vsf_constructor.py` のリグレッション — `construct()` の返り値フォーマットが変わるため、テストの期待値定義を更新しなければテストが失敗する

---

## 参考資料

- spaCy Token API: [Token attributes](https://spacy.io/api/token) — `Token` オブジェクトのプロパティ参照
- Python 型ヒント: [PEP 604 – Union types](https://peps.python.org/pep-0604/) — `X | Y` 表記の根拠
- 要件定義書: `.kiro/specs/vsf-string-constructor-return-type/requirements.md`
