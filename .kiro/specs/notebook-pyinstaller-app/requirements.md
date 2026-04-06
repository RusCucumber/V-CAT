# Requirements Document

## Project Description (Input)
notebook.spec を実装し、pyinstaller による stand-alone python app の設定を行う。

関連: GitHub Issue #29 ([feat] notebook.spec (PyInstaller 設定) の実装)、Parent Issue #25

## はじめに

本フィーチャーは、VSF Freq Counter の marimo ベース GUI アプリ（`src/notebook.py`）を PyInstaller を用いてスタンドアロン実行ファイルとしてバンドルするための `notebook.spec` を実装するものである。

対象バイナリは以下を含む:
- `src/notebook.py`（marimo アプリ本体）
- `src/launcher.py`（エントリポイント）
- spaCy モデル（`en_core_web_sm`・`en_core_web_trf`・`en_ud_L1_combined_trf`）
- marimo の全リソース

既存実装（`notebook.py`、`launcher.py`、`multi_file_vsf_processor.py`）は完成済みであり、本フィーチャーのスコープは `notebook.spec` の実装のみとする。

---

## Requirements

### Requirement 1: PyInstaller spec ファイルの基本構成

**Objective:** 研究者として、`uv run pyinstaller notebook.spec` の単一コマンドでスタンドアロン実行ファイルをビルドしたい。そうすることで、コード変更後に一貫したビルドプロセスを再現できる。

#### Acceptance Criteria

1. The notebook.spec shall `src/launcher.py` をエントリーポイント（`Analysis` ブロックの `scripts`）として指定する。
2. The notebook.spec shall `dist/notebook/` ディレクトリに `onedir` 形式でバンドルを出力する（EXE 名は `notebook`）。
3. When `uv run pyinstaller notebook.spec` を実行したとき、the PyInstaller build process shall エラーなく完了し、`dist/notebook/` に実行ファイルを生成する。
4. The notebook.spec shall `pathex` に `src/` を含め、`vsf_freq_counter` パッケージが正しく解決されるようにする。

---

### Requirement 2: データファイルの同梱

**Objective:** 研究者として、ビルド済みアプリが spaCy モデルと `notebook.py` を内包した状態で動作してほしい。そうすることで、ユーザが別途モデルをインストールする必要がなくなる。

#### Acceptance Criteria

1. The notebook.spec shall `src/notebook.py` を `datas` に追加し、バンドル内のルート（`'.'`）に配置する。
2. The notebook.spec shall `spacy.util.get_package_path('en_core_web_sm')` の返却パスを `datas` に追加し、バンドル内の `en_core_web_sm/` に配置する。
3. The notebook.spec shall `spacy.util.get_package_path('en_core_web_trf')` の返却パスを `datas` に追加し、バンドル内の `en_core_web_trf/` に配置する。
4. The notebook.spec shall `spacy.util.get_package_path('en_ud_L1_combined_trf')` の返却パスを `datas` に追加し、バンドル内の `en_ud_L1_combined_trf/` に配置する。
5. When バンドル済み実行ファイルが起動したとき、the VSF Freq Counter App shall `sys._MEIPASS` 配下のモデルパスを参照して spaCy モデルをロードできる。

---

### Requirement 3: 隠れインポートの宣言

**Objective:** 研究者として、バンドル済みアプリが spaCy・thinc・transformers の動的インポートによる実行時エラーなく起動してほしい。

#### Acceptance Criteria

1. The notebook.spec shall `hiddenimports` に `spacy`、`thinc` を含める。
2. The notebook.spec shall `hiddenimports` に `en_core_web_sm`、`en_core_web_trf`、`en_ud_L1_combined_trf` を含める。
3. The notebook.spec shall `hiddenimports` に `transformers`、`torch`、`thinc.backends` を含める。
4. If バンドル時に `ModuleNotFoundError` が発生したとき、the notebook.spec shall 該当モジュールを `hiddenimports` に追加することで解決できるよう、隠れインポートリストを拡張可能な構造（Python リスト変数）で定義する。

---

### Requirement 4: marimo リソースの完全収集

**Objective:** 研究者として、marimo の UI コンポーネントとフロントエンドリソースがバンドルに含まれ、アプリが正常に描画されてほしい。

#### Acceptance Criteria

1. The notebook.spec shall `PyInstaller.utils.hooks.collect_all('marimo')` を呼び出し、返却された `datas`・`binaries`・`hiddenimports` を各セクションにマージする。
2. The notebook.spec shall `collect_all` による `datas_marimo`、`binaries_marimo`、`hiddenimports_marimo` を `Analysis` ブロックの対応する引数にそれぞれ結合する（`+` 演算子で連結）。
3. When バンドル済み実行ファイルを起動してブラウザでアクセスしたとき、the VSF Freq Counter App shall marimo の UI（フォルダ入力・実行ボタン・データフレームビュー・コンコーダンスビュー）を正常に表示する。

---

### Requirement 5: ビルド検証と動作確認

**Objective:** 研究者として、ビルド済み実行ファイルが開発環境と同等の解析結果を返すことを確認したい。

#### Acceptance Criteria

1. When `dist/notebook/notebook`（macOS/Linux）または `dist/notebook/notebook.exe`（Windows）を実行したとき、the VSF Freq Counter App shall ブラウザで marimo アプリが起動する（`--no-token` フラグによりブラウザ自動起動）。
2. When バンドル済みアプリでフォルダを選択して「Run Analysis」を実行したとき、the VSF Freq Counter App shall `.txt` ファイルを処理して頻度表を表示する。
3. The notebook.spec shall `uv run marimo run src/notebook.py` で確認できる開発環境と同一の処理結果をバンドル環境でも再現する。
4. If `notebook.py` が `sys._MEIPASS` に見つからないとき、the VSF Freq Counter App shall `launcher.py` が標準エラーにエラーメッセージを出力してコード `1` で終了する。
