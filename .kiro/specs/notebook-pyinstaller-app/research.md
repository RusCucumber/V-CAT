# Research & Design Decisions

---
**Feature**: `notebook-pyinstaller-app`  
**Discovery Scope**: Complex Integration  
**Key Findings**:
- `collect_all('model_name')` は `spacy.util.get_package_path()` + datas より優れる。Python パッケージモジュール（hiddenimports）とデータファイル（datas）を同時収集し、frozen 環境での `spacy.load('model_name')` を安全に解決する
- `en_core_web_trf` はソースコードで直接ロードされていないが、`en_ud_L1_combined_trf` の transformer パイプラインが内部依存する可能性があるためバンドルに含める
- `collect_all('marimo')` は 1535 datas / 475 hiddenimports を返す（実測）。spaCy / thinc は `_pyinstaller_hooks_contrib` の既存フックが自動適用されるが、transformer モデルに必要な `transformers`・`torch` は spec 内で `collect_all` または明示的な hiddenimports 追加が必要

---

## Research Log

### spaCy モデルの frozen 環境でのロード方法

- **Context**: `spacy.load('model_name')` は frozen 環境でパッケージを importlib 経由で解決する。`datas` だけでモデルファイルを配置しても Python パッケージとして登録されなければロードが失敗する。
- **Sources Consulted**: PyInstaller 公式ドキュメント、`_pyinstaller_hooks_contrib` ソースコード（`hook-spacy.py`）、`collect_all` 実測
- **Findings**:
  - `collect_all('en_core_web_sm')` の出力: datas 29件、hiddenimports `['en_core_web_sm']`
  - datas の宛先パスは `en_core_web_sm/en_core_web_sm-3.5.0/...`（パッケージルートからの相対パスを保持）
  - hiddenimports によりパッケージモジュールが `sys._MEIPASS` に展開され、`spacy.load()` の `importlib.import_module('en_core_web_sm')` が成功する
  - `collect_all('en_ud_L1_combined_trf')`: datas 19件、hiddenimports `['en_ud_L1_combined_trf']`
- **Implications**: spec では `spacy.util.get_package_path()` を使わず、モデルパッケージに対して `collect_all()` を使用する

### marimo + PyInstaller 互換性

- **Context**: marimo は `ast.parse()` / `inspect.getsource()` を内部で使用（53 箇所確認）。Nuitka が静的解析でこれらの動的コードと非互換だったが、PyInstaller はソースをそのままバンドルするため問題なし。
- **Sources Consulted**: marimo ソースコード調査、WebSearch 結果
- **Findings**:
  - marimo の `run` モードは `notebook.py` をファイルとして読み込む（`ast.parse()` でセル定義を解析）
  - `notebook.py` を `datas` にソースファイルとして含めることで、`sys._MEIPASS/notebook.py` としてアクセス可能になる
  - `launcher.py` の `_resolve_notebook_path()` が frozen/dev 両環境でパスを解決する設計になっている
  - `collect_all('marimo')` で 1535 datas（フロントエンドアセット含む）が自動収集される
- **Implications**: marimo との互換性リスクは低い。`notebook.py` を `datas` に含めるだけで解決する

### transformers / torch のバンドル

- **Context**: `en_core_web_trf`（spaCy transformer モデル）は HuggingFace transformers と torch に依存する。これらは動的インポートが多く、PyInstaller の自動解析だけでは不足する可能性がある。
- **Sources Consulted**: WebSearch（PyInstaller transformers/torch）、pyinstaller GitHub discussions
- **Findings**:
  - `collect_all('transformers')` と `collect_all('torch')` を使用することが推奨される
  - transformer モデルの重み（.bin / .safetensors）は spaCy モデルパッケージの datas 内に含まれる
  - `spacy.prefer_gpu()` は frozen 環境でも動作するが、CUDA 依存ライブラリの追加 binaries が必要になる場合がある（CPU 環境では不要）
- **Implications**: `collect_all('transformers')` と `collect_all('torch')` を spec に追加する。ただしサイズが大幅に増加する可能性がある

### PyInstaller 6.x spec ファイル構造

- **Context**: spec ファイルの標準的な 4 ブロック構成を確認。
- **Sources Consulted**: PyInstaller 6.19.0 公式ドキュメント
- **Findings**:
  - `Analysis` → `PYZ` → `EXE` → `COLLECT` の順序
  - `onedir` モードでは `COLLECT` が必須（`onefile` では不要）
  - `pathex` に `src/` を追加することで `vsf_freq_counter` パッケージが解決される
  - `datas` は `(src_path, dest_dir)` タプルのリスト
  - spec ファイル内で Python コードが実行されるため、`import spacy` や `collect_all()` の呼び出しが可能

---

## Architecture Pattern Evaluation

| Option | Description | Strengths | Risks / Limitations | Notes |
|--------|-------------|-----------|---------------------|-------|
| A: `spacy.util.get_package_path()` + datas のみ | モデルファイルを手動で datas に追加 | 明示的でシンプル | hiddenimports が不足し `spacy.load()` が失敗する恐れ | 要件 2.2〜2.4 の当初案だが不完全 |
| B: `collect_all()` for each model package（採用） | `collect_all('en_core_web_sm')` 等で datas + hiddenimports を自動収集 | frozen 環境での `spacy.load()` を確実に解決。コードが簡潔 | datas に重複が生じる可能性（無害） | `collect_all` 実測で動作確認済み |
| C: ランタイムフック + `sys._MEIPASS` パス直渡し | 起動時に `spacy.util.set_data_path()` を呼び出し | フルコントロール | 実装が複雑。`launcher.py` の変更が必要 | `launcher.py` を変更せず済む Option B を優先 |

---

## Design Decisions

### Decision: スペックファイル内でのモデルリソース収集方法

- **Context**: `spacy.load('model_name')` を frozen 環境で動作させるために、モデルファイルとパッケージモジュール両方を bundle に含める必要がある
- **Alternatives Considered**:
  1. `spacy.util.get_package_path()` → datas 追加のみ（パッケージモジュール不足）
  2. `collect_all('model_package')` → datas + hiddenimports 両方を自動収集
  3. ランタイムフック + `sys._MEIPASS` 直接参照
- **Selected Approach**: `collect_all('en_core_web_sm')` / `collect_all('en_ud_L1_combined_trf')` を使用
- **Rationale**: `collect_all` が hiddenimports として `'en_core_web_sm'` 等を自動登録し、frozen 環境での `importlib.import_module('en_core_web_sm')` を成功させる。`launcher.py` の変更不要
- **Trade-offs**: datas のサイズが若干増加するが、確実な動作を優先
- **Follow-up**: `en_core_web_trf` の実際の必要性を動作確認時に検証。不要であれば除外可

### Decision: `collect_all('transformers')` と `collect_all('torch')` の扱い

- **Context**: transformer パイプラインが動的インポートを多用するため、自動解析では不足する
- **Alternatives Considered**:
  1. `collect_all('transformers')` + `collect_all('torch')` → 完全収集（サイズ増大）
  2. 必要な hiddenimports を手動で列挙（メンテナンスコスト高）
  3. ビルド後エラーに基づき逐次追加（トライアンドエラー）
- **Selected Approach**: `collect_all('transformers')` を追加し、`torch` は既存フック（`_pyinstaller_hooks_contrib`）に委ねる
- **Rationale**: `transformers` のフックは hooks-contrib に存在しない（要確認）。手動 hiddenimports より `collect_all` が確実
- **Trade-offs**: バンドルサイズ増加（transformers は大きい）。ただし spaCy transformer モデルを含む時点でサイズは 1-2 GB を見込んでいる
- **Follow-up**: `_pyinstaller_hooks_contrib` に `transformers` フックが存在するか確認。存在すれば `collect_all` は不要

---

## Risks & Mitigations

- **spaCy モデルロード失敗** — `collect_all()` で hiddenimports を確実に登録することで緩和。動作確認でエラーが出た場合は `collect_all('transformers')` / `collect_all('torch')` を追加
- **バンドルサイズ超過（>2GB）** — `collect_all('transformers')` のサイズ実測後、不要なモデルやキャッシュを除外する `excludes` を検討
- **marimo フロントエンドリソース欠落** — `collect_all('marimo')` の 1535 datas で網羅済み。動作確認で UI が正常描画されることを確認
- **モデル名の大文字区別ミス** — spec 内では常に `'en_ud_L1_combined_trf'`（大文字 `L`）を使用。小文字表記は `ModuleNotFoundError` を引き起こす

---

## References

- [PyInstaller 6.x Spec Files](https://pyinstaller.org/en/stable/spec-files.html)
- [PyInstaller Runtime Information](https://pyinstaller.org/en/stable/runtime-information.html)
- [pyinstaller-hooks-contrib stdhooks](https://github.com/pyinstaller/pyinstaller-hooks-contrib)
