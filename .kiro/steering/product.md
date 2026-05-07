# Product Overview

VSF Freq Counter（動詞下位範疇化フレーム頻度カウンター）は、英語コーパスからVSF（Verb Subcategorization Frames）を抽出・集計するNLP研究ツールである。言語習得研究や教育言語学の分野における動詞の統語パターン分析を支援する。

## Core Capabilities

- **コーパス解析**: spaCyによる依存構造解析を通じてVSFを抽出
- **VSF構築**: 複数のVSF構築アルゴリズムを提供（TAASSC準拠・動詞タイプ付き）
- **頻度集計**: VSFの出現頻度テーブルを生成し、正規化・フィルタリングを適用
- **文書読み込み**: テキストファイル（通常形式・COCA形式）のロードと前処理
- **バッチ処理**: `MultiFileVSFProcessor`によりフォルダ内の複数`.txt`ファイルを一括処理し、token_table・freq_tableを生成
- **インタラクティブGUI**: marimoベースのノートブックアプリケーション（`src/notebook.py`）。コンコーダンスビュー（`build_concordance_html`）により選択した構文の用例をHTML形式で表示
- **LLMデータ品質パイプライン**: Claude APIによる自動アノテーション（`is_correct`/`is_fixed`ラベル付与）とOllamaローカルモデルによるVSF抽出エラー訂正の評価を行うスクリプト群（`scripts/`）
- **エラー訂正パイプライン**: ルールベース検出 → LLMエラー検出 → LLMエラー訂正の3段階でtoken_tableのVSF抽出エラーを自動訂正する（`VerbConstructionCorrector`、メインパッケージ内に統合）

## Target Use Cases

- 第二言語習得（SLA）研究者によるコーパスの動詞パターン分析
- 英語教育用教材開発のための頻度データ生成
- TAASSC（Tool for the Automatic Analysis of Syntactic Sophistication and Complexity）に関連する研究

## Value Proposition

カスタムNLPモデル（`en_ud_L1_combined_trf`）とUD（Universal Dependencies）タグセットを組み合わせることで、第二言語学習者コーパスに特化した高精度なVSF抽出を実現する。抽象クラスによる拡張可能な設計により、新しいVSF定義やコーパス形式に柔軟に対応できる。

---
_Focus on patterns and purpose, not exhaustive feature lists_
