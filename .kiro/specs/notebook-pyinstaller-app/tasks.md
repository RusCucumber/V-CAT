# 実装計画: notebook-pyinstaller-app

## タスク一覧

- [x] 1. notebook.spec の基本骨格を実装する
- [x] 1.1 Analysis ブロックの基本設定を実装する
  - `src/launcher.py` をエントリポイント（`scripts`）として指定する
  - `Path(SPEC).parent` で `project_root` を解決し、`pathex` に `src/` を追加する
  - `onedir` 形式で出力先を `dist/notebook/` とするパラメータを設定する（EXE `name='notebook'`、COLLECT `name='notebook'`）
  - `console=True`、`debug=False`、`strip=False` を EXE ブロックに設定する
  - _Requirements: 1.1, 1.2, 1.4_

- [x] 1.2 PYZ / EXE / COLLECT ブロックを実装する
  - Analysis の `pure` から PYZ アーカイブを生成する
  - PYZ と `a.scripts` を EXE ブロックでリンクする
  - EXE・`a.datas`・`a.binaries`・`a.zipfiles` を COLLECT ブロックで `dist/notebook/` に集約する
  - _Requirements: 1.2, 1.3, 5.1_

- [ ] 2. PreBuild Helper でリソースとデータを収集する
- [ ] 2.1 marimo の全リソースを収集してバンドルに含める
  - `collect_all('marimo')` を呼び出し `datas_marimo`・`binaries_marimo`・`hiddenimports_marimo` に分解して格納する
  - Analysis の `datas`・`binaries`・`hiddenimports` それぞれに `+` 演算子で結合する
  - _Requirements: 4.1, 4.2_

- [ ] 2.2 spaCy モデル 3 種のデータファイルを収集してバンドルに含める
  - `collect_all('en_core_web_sm')` / `collect_all('en_core_web_trf')` / `collect_all('en_ud_L1_combined_trf')` を呼び出し、それぞれ `datas_*`・`hiddenimports_*` に分解する（大文字 `L1` に注意）
  - 収集した datas と hiddenimports を Analysis ブロックの対応する引数に結合する
  - frozen 環境で `spacy.load()` が `sys._MEIPASS` 経由でモデルを発見できることを前提とし、`hiddenimports` でモジュールエントリポイントを保持する
  - _Requirements: 2.2, 2.3, 2.4, 2.5_

- [ ] 2.3 notebook.py をバンドルのルートに配置する
  - Analysis の `datas` に `('src/notebook.py', '.')` タプルを追加し、`sys._MEIPASS` 直下に配置する
  - `launcher.py` の `_resolve_notebook_path()` が `base_dir / 'notebook.py'` で参照できることを確認する
  - _Requirements: 2.1_

- [ ] 2.4 transformers・torch・thinc の動的インポートを宣言する
  - `EXTRA_HIDDEN_IMPORTS: list[str] = ['transformers', 'torch', 'thinc.backends']` を定義する（`collect_all` は使用しない）
  - spaCy・thinc の基本モジュール（Req 3.1 で指定）が `_pyinstaller_hooks_contrib` の既存フックでカバーされていることを確認し、不足があれば `EXTRA_HIDDEN_IMPORTS` に追記する
  - spaCy モデルパッケージ自体（`en_core_web_sm` 等）は Task 2.2 の `collect_all` hidden imports でカバー済みのため重複追加しない
  - 将来の `ModuleNotFoundError` に備え、リスト構造を拡張可能な形で維持する
  - _Requirements: 3.1, 3.2, 3.3, 3.4_

- [ ] 3. ビルドと動作を検証する
- [ ] 3.1 ビルドコマンドの正常完了を確認する
  - `uv run pyinstaller notebook.spec` を実行してエラーなく完了することを確認する
  - `dist/notebook/` ディレクトリと `dist/notebook/notebook`（macOS/Linux）または `dist/notebook/notebook.exe`（Windows）が生成されることを確認する
  - `build/notebook/warn-notebook.txt` を確認し、各モデルパッケージのデータが収集されていることを検証する
  - _Requirements: 1.3_

- [ ] 3.2 バンドル済みアプリの起動と解析機能を確認する
  - `dist/notebook/notebook` を実行してブラウザで marimo UI（フォルダ入力・実行ボタン・データフレームビュー・コンコーダンスビュー）が表示されることを確認する
  - フォルダを選択して「Run Analysis」を実行し、`.txt` ファイルが処理されて頻度表が表示されることを確認する
  - `uv run marimo run src/notebook.py` の開発環境と同一の処理結果が得られることを確認する
  - _Requirements: 4.3, 5.1, 5.2, 5.3_

- [ ]* 3.3 notebook.py 未検出時のエラー終了を確認する
  - `dist/notebook/notebook.py` を削除した状態で実行ファイルを起動する
  - 標準エラーにエラーメッセージが出力され、exit code 1 で終了することを確認する（`launcher.py` の `_resolve_notebook_path()` 実装済み）
  - _Requirements: 5.4_
