# ギャップ分析レポート

**フィーチャー**: vsf-string-constructor-return-type  
**分析日**: 2026-04-02  
**対象 Issue**: RusCucumber/vsf-freq-counter#14

---

## 1. 現状調査

### 1.1 影響対象ファイル

| ファイル | 役割 | 変更必要性 |
|---|---|---|
| `src/vsf_freq_counter/pipeline/vsf_constructor_modules/vsf_string_constructor.py` | `VSFStringConstructor` 抽象クラス + 2具体クラス | **要変更**（コア） |
| `src/vsf_freq_counter/pipeline/vsf_constructor.py` | `VSFConstructor` 抽象クラス + 2具体クラス | **要変更**（中間層） |
| `src/vsf_freq_counter/vsf_frequency_corpus_builder.py` | ファサード（パイプライン統合） | **要変更**（呼び出し元） |
| `tests/test_vac_string_constructor.py` | `RefinedTAASSCVACStringConstructor` テスト | **要変更**（返り値アサーション） |
| `tests/test_vsf_string_constructor.py` | `VerbTypeTaggedVSFStringConstuctor` テスト | **要変更**（`construct_vsf_string` テスト未実装、追加必要） |
| `tests/test_vsf_constructor.py` | `RefinedTAASSCVACConstructor` テスト | **要変更**（アンパック変更） |
| `tests/test_vsf_frequency_corpus_builder.py` | 統合テスト | **要確認**（`pd.DataFrame` 返り値は不変） |

### 1.2 既存インターフェースの現状

```python
# 変更前（現状）
class VSFStringConstructor(metaclass=ABCMeta):
    def construct_vsf_string(...) -> str | None
    def construct_vsf_string_from_list(...) -> list[str | None]
    def __call__(...) -> list[str | None]

class VSFConstructor(metaclass=ABCMeta):
    def construct(doc: str) -> tuple[list[Token], list[str | None]]
```

### 1.3 変数命名の整理（確定済み）

> ✅ **確定**（2026-04-02 ユーザー確認）
>
> 返り値に追加する `list[Token]` は **案A: auxiliary 等を除外した spaCy `Token` オブジェクトのリスト** とする。
>
> 命名規則：
> - 新返り値（`list[Token]`）変数名: **`vsf_token_list`**
> - 内部文字列ラベルリスト（`list[str]`）変数名: **`vsf_label_list`** のまま維持

---

## 2. 要件フィージビリティ分析

### 2.1 技術的ニーズと既存資産のマッピング

| 要件 | 技術的ニーズ | 既存資産 | ギャップ種別 |
|---|---|---|---|
| 要件1: 抽象クラス返り値型変更 | 型アノテーション変更 + ABCMeta | `VSFStringConstructor` (ABCMeta) | なし（変更のみ） |
| 要件2: `RefinedTAASSCVACStringConstructor` 変更 | `construct_vsf_string` の戻り値追加 | 実装済み (ll.215–264) | なし（拡張のみ） |
| 要件3: `VerbTypeTaggedVSFStringConstuctor` 変更 | 同上 | 実装済み (ll.557–599) | なし（拡張のみ） |
| 要件4: `VSFConstructor.construct()` 型変更 | 型アノテーション + アンパック変更 | `construct()` 実装済み | なし（変更のみ） |
| 要件5: `VSFFrequencyCorpusBuilder` 対応 | `vsf_string_list` 抽出ロジック追加 | 2クラスに `create_vsf_frequency_corpus()` | **Missing**: `list[tuple]` から `list[str\|None]` への変換ロジック |
| 要件6: mypy / テスト | 型ヒント整合性 | mypy 設定済み | **Missing**: `test_vsf_string_constructor.py` に `construct_vsf_string` テスト未実装 |

### 2.2 `VSFFrequencyTableMaker` との互換性

`VSFFrequencyTableMaker.make_vsf_frequency_table()` は `list[str|None]` を受け取る仕様のまま（変更不要）。そのため、**`VSFFrequencyCorpusBuilder` 側で新しい返り値からVSF文字列のみを抽出するロジックが必要**。

```python
# 変更後の想定（VSFFrequencyCorpusBuilder）
verb_list, vsf_result_list = self.vsf_constructor.construct(doc)
vsf_string_list = [vsf_str for vsf_str, _ in vsf_result_list]  # 例
df = self.vsf_frequency_table_maker.make_vsf_frequency_table(verb_list, vsf_string_list)
```

### 2.3 テストへの影響

`tests/test_vac_string_constructor.py` は `construct_vsf_string()` の返り値を直接 `result == "nsubj-v-obj"` などで検証している箇所（ll.497, 543, 589, 634, 682）がある。これらはすべて **タプルへの変換後に `result[0]`** でアクセスする形に修正が必要。

`tests/test_vsf_constructor.py` の `test_vsf_constructor` は `vsf_string_list_result` を `vsf_string_list_expect`（`list[str]`）と比較している（l.68）。変更後は `list[tuple]` となるため、**比較ロジックの更新が必要**。

---

## 3. 実装アプローチ評価

### Option A: 既存コンポーネントを直接拡張（推奨）

**変更対象ファイル**:
1. `vsf_string_constructor.py` — 抽象クラスの型アノテーション変更 + 2具体クラスの `construct_vsf_string` / `construct_vsf_string_from_list` / `__call__` 実装変更
2. `vsf_constructor.py` — `VSFConstructor.construct()` 型アノテーション変更 + 2具体クラスの `construct()` 変更
3. `vsf_frequency_corpus_builder.py` — `vsf_string_list` 抽出ロジック追加

**トレードオフ**:
- ✅ 新規ファイル不要、最小限の変更
- ✅ 既存パターン踏襲（ABCMeta + 具体クラス）
- ✅ `VSFFrequencyTableMaker` 変更不要（後方互換維持）
- ❌ 変更箇所が3ファイル・6メソッド以上と広範囲
- ❌ テストの修正箇所も多い

### Option B: 新コンポーネント作成（非推奨）

`VerbTypeTaggedVSFStringConstuctorWithLabelList` のような新クラスを追加する案。既存クラスを温存できるが、コード重複が甚大で steering の「抽象クラス駆動設計」に反するため非推奨。

### Option C: ハイブリッド（非推奨）

今回は明確な責任分離の必要がなく、Option A で十分に対応可能。

---

## 4. スコープ外（設計フェーズへ持ち越し）

- `test_vac_string_constructor.py` の全修正箇所の洗い出し（詳細は設計フェーズで）

---

## 5. 実装複雑度・リスク評価

| 観点 | 評価 | 根拠 |
|---|---|---|
| **工数** | **S（1〜3日）** | 既存パターンの型変更が中心。新規アルゴリズムなし |
| **リスク** | **低** | 変更は型アノテーションとタプル返却への変換のみ。`VSFFrequencyTableMaker` は無変更 |

**リスク詳細**:
- `test_vac_string_constructor.py` の変更漏れによるテスト失敗リスク → テスト修正を忘れず実施
- `vsf_label_list` の型（`list[Token]` vs `list[str]`）の認識齟齬 → 設計フェーズで確定必須

---

## 6. 設計フェーズへの推奨事項

1. **採用アプローチ**: Option A（既存コンポーネント直接拡張）
2. **優先確認事項**: `vsf_label_list` の返却型が `list[Token]` か `list[str]` かをユーザーと確認
3. **設計フェーズで決定すべき事項**:
   - `VSFFrequencyCorpusBuilder` での `vsf_string_list` 抽出の具体的な実装パターン
   - `test_vac_string_constructor.py` / `test_vsf_constructor.py` の修正戦略
   - `vsf_token_list` の内容（auxiliary を除外した `verb_dependent_token_list` のサブセット）の確定
