# 実装タスク: delta-p-pipeline

## タスク一覧

- [ ] 1. 連想強度計算の抽象基底と Delta P 実装を新規ファイルに作成する
- [x] 1.1 VerbConstructionAssociationMeasureCalculator 抽象クラスを定義する
  - ABCMeta を metaclass として使用し、直接インスタンス化を禁止する抽象クラスを作成する
  - `calculate(freq_table)` を抽象メソッドとして宣言し、DataFrame を受け取り DataFrame を返す契約を定義する
  - `__call__` を `calculate` の非抽象エイリアスとして同一クラスに実装する（具体サブクラスでの再宣言は不要）
  - 全引数・戻り値に型ヒントを付与し、mypy 準拠にする
  - _Requirements: 1.1, 1.2, 1.3, 1.4_

- [ ] 1.2 DeltaPCalculator の計算ロジックを実装する
  - `VerbConstructionAssociationMeasureCalculator` を継承した具体クラスを同一ファイルに追加する
  - `calculate` の先頭で `verb_construction_frequency`, `verb_frequency`, `construction_frequency` 列の存在を検証し、欠損時は `ValueError` を発生させる
  - `N = sum(verb_construction_frequency)` を算出し、`P(c|v) = verb_construction_frequency / verb_frequency`、`P(c|¬v) = (construction_frequency − verb_construction_frequency) / (N − verb_frequency)` をベクトル演算で計算する
  - `verb_frequency == N` となる行は `P(c|¬v)` を `NaN` とし、例外を発生させず `delta_p = NaN` を代入する
  - 入力 DataFrame を変更せず、コピーに `delta_p` 列を付加して返す
  - 全引数・戻り値に型ヒントを付与し、ruff check / ruff format を通過させる
  - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 5.1, 5.2, 5.3_

- [ ] 2. パイプラインオーケストレーターに Delta P 計算を統合する
- [ ] 2.1 MultiFileVSFProcessor に連想強度計算の抽象プロパティを追加する
  - 既存5プロパティ（`document_loader` 等）と同じパターンで `association_calculator` を `@property @abstractmethod` として宣言する
  - 戻り値型を `VerbConstructionAssociationMeasureCalculator` とし、必要なインポートを追加する
  - _Requirements: 3.1_

- [ ] 2.2 BasicMultiFileVSFProcessor を Delta P 計算に対応させる
  - コンストラクタに `association_calculator: VerbConstructionAssociationMeasureCalculator` を必須引数として追加し、インスタンス変数に格納する
  - `@property association_calculator` を既存5プロパティと同じパターンで実装し、抽象プロパティを充足させる
  - `summarize_vsf_frequency_table` 完了直後に `association_calculator.calculate(freq_table)` を呼び出し、結果を `return` の直前に差し込む
  - 例外をラップせず上位に伝播させる
  - _Requirements: 3.2, 3.3, 3.4, 3.5_

- [ ] 3. (P) 新規モジュールの単体テストを実装する
- [ ] 3.1 VerbConstructionAssociationMeasureCalculator の契約テストを書く
  - ABCMeta を metaclass として使用していることを確認する
  - 直接インスタンス化で `TypeError` が発生することを確認する
  - `calculate` が `__abstractmethods__` に含まれることを確認する
  - （タスク 2 と並行実行可能：このタスクは新規テストファイルのみを操作する）
  - _Requirements: 1.1, 1.2, 1.3, 1.4_

- [ ] 3.2 DeltaPCalculator の計算ロジック・境界値テストを書く
  - 正常入力で `delta_p` 列が追加された DataFrame が返されることを確認する
  - 具体的な数値で `ΔP(c|v) = P(c|v) − P(c|¬v)` の計算値を検証する
  - `verb_frequency == N` の行で `delta_p` が `NaN` であることを確認する
  - 入力 DataFrame が変更されないことを確認する
  - 必要列が欠損する場合に `ValueError` が発生することを確認する
  - `__call__` が `calculate` と同じ結果を返すことを確認する
  - `VerbConstructionAssociationMeasureCalculator` のサブクラスであることを確認する
  - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 5.3_

- [ ] 4. 既存の呼び出し元を新しいインターフェースに対応させる
- [ ] 4.1 (P) パイプラインモジュールのパブリック API に新クラスを追加する
  - `pipeline/__init__.py` に `VerbConstructionAssociationMeasureCalculator` と `DeltaPCalculator` のインポートを追加する
  - 両クラスを `__all__` に追記する
  - _Requirements: 4.1, 4.2_

- [ ] 4.2 (P) ノートブックアプリと学習データスクリプトを更新する
  - `notebook.py` の `BasicMultiFileVSFProcessor(...)` 呼び出しに `association_calculator=DeltaPCalculator()` を追加する
  - `01_build_token_table.py` の `BasicMultiFileVSFProcessor(...)` 呼び出しに `association_calculator=DeltaPCalculator()` を追加する
  - _Requirements: 4.3, 4.4_

- [ ] 5. パイプライン統合テストを更新・追加する
- [ ] 5.1 既存の BasicMultiFileVSFProcessor テストを新しい API に対応させる
  - `_build_processor()` ヘルパーに `association_calculator=MagicMock()` を追加し、`calculate.return_value` を summarized freq_df に設定する
  - テスト中の2箇所のインライン `BasicMultiFileVSFProcessor` 実装を `_build_processor()` に統合する
  - `test_multi_file_vsf_processor_abstract_properties` に `association_calculator` が `__abstractmethods__` に含まれることの検証を追加する
  - _Requirements: 4.5_

- [ ] 5.2 end-to-end 統合テストを追加する
  - 実 `DeltaPCalculator` を `BasicMultiFileVSFProcessor` に注入し、`process_folder`（または `process_files`）の返り値 freq_table に `delta_p` 列が存在することを確認する
  - `association_calculator.calculate` が `freq_table_summarizer.summarize` の後に呼ばれることを MagicMock の呼び出し順検証で確認する
  - _Requirements: 3.3, 3.5_
