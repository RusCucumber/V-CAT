# Design Document: notebook-pyinstaller-app

## Overview

本フィーチャーは、VSF Freq Counter の marimo ベース GUI アプリ（`src/notebook.py`）を PyInstaller でスタンドアロン実行ファイルとしてバンドルするための `notebook.spec` を実装する。研究者はコードなしで `uv run pyinstaller notebook.spec` の単一コマンドを実行し、`dist/notebook/` にスタンドアロンアプリを生成できる。

`notebook.py`・`launcher.py`・`multi_file_vsf_processor.py` はすべて実装済みであり、本設計のスコープは `notebook.spec` の定義のみとする。

### Goals

- `uv run pyinstaller notebook.spec` で再現性のあるビルドを実現する
- spaCy モデル 3 種と marimo リソースをバンドルし、ユーザによる追加インストールを不要にする
- frozen 環境で `spacy.load('en_ud_L1_combined_trf')` と `spacy.load('en_core_web_sm')` が正常動作することを保証する

### Non-Goals

- `notebook.py`・`launcher.py` の変更（実装済みを前提とする）
- Windows / Linux 向けのクロスコンパイル（各 OS でネイティブビルドを想定）
- `onefile` 形式でのバンドル（起動速度を考慮し `onedir` のみ）
- GPU CUDA バンドル（`spacy.prefer_gpu()` は実行時に判定するため、CUDA ライブラリは対象外）

---

## Architecture

### Existing Architecture Analysis

ビルドパイプラインの既存構成を以下に示す:

- `src/launcher.py`: `_resolve_base_dir()` → `_resolve_notebook_path()` → `_launch_marimo()` の 3 段階でエントリポイントを処理。frozen 環境（`sys.frozen == True`）では `sys._MEIPASS` を基底ディレクトリとして使用する。
- `src/notebook.py`: marimo がソースとして読み込む。`ast.parse()` で解析されるため、`.pyc` ではなく `.py` として `datas` に含める必要がある。
- `_pyinstaller_hooks_contrib`: `hook-spacy.py`（`collect_data_files('spacy')` + `collect_submodules('spacy')`）と `hook-thinc.py` が既存フックとして自動適用される。
- **frozen 環境でのモデル解決メカニズム（Issue 3 対応）**: PyInstaller onedir バンドルは起動時に `sys._MEIPASS`（バンドルの展開ディレクトリ）を自動的に `sys.path` の先頭に追加する。`spacy.load('en_ud_L1_combined_trf')` は内部で `importlib.import_module('en_ud_L1_combined_trf')` を呼び出すため、`hiddenimports` によってバンドルに含められたモデルパッケージが `sys.path` 経由で発見される。`hook-spacy.py` の `collect_submodules('spacy')` が spaCy の entry point スキャン機能を保持するため、カスタムモデルのファクトリ登録も frozen 環境で有効になる。

### Architecture Pattern & Boundary Map

```mermaid
graph TB
    subgraph Build
        Spec[notebook.spec]
        Spec --> Analysis[Analysis Block]
        Analysis --> PYZ[PYZ Block]
        PYZ --> EXE[EXE Block]
        EXE --> COLLECT[COLLECT Block]
        COLLECT --> Bundle[dist/notebook/]
    end

    subgraph Resources
        Launcher[src/launcher.py]
        Notebook[src/notebook.py]
        SpacySM[en_core_web_sm]
        SpacyTrf[en_core_web_trf]
        SpacyL1[en_ud_L1_combined_trf]
        Marimo[marimo package]
    end

    subgraph Runtime
        Bundle --> FrozenLauncher[notebook executable]
        FrozenLauncher --> ResolveBase[_resolve_base_dir MEIPASS]
        ResolveBase --> LaunchMarimo[marimo run notebook.py]
        LaunchMarimo --> SpacyLoad[spacy.load via hiddenimports]
    end

    Launcher --> Analysis
    Notebook --> Analysis
    SpacySM --> Analysis
    SpacyTrf --> Analysis
    SpacyL1 --> Analysis
    Marimo --> Analysis
```

**Architecture Integration**:
- Selected pattern: **Build-time resource aggregation** — `collect_all()` で各パッケージのリソースを収集し、`Analysis` ブロックで集約する
- Existing patterns preserved: `launcher.py` の `sys.frozen` 判定パターンを変更せず維持
- New components: `notebook.spec`（1 ファイル）のみ
- Steering compliance: `src/` パッケージ構造・`uv` ワークフロー・PyInstaller 採用方針に準拠

### Technology Stack

| Layer | Choice / Version | Role | Notes |
|-------|-----------------|------|-------|
| Build Tool | PyInstaller 6.19.0 | `notebook.spec` の処理・バンドル生成 | `dev` 依存に追加済み |
| GUI Framework | marimo >= 0.22.4 | `collect_all('marimo')` で全リソース収集 | hooks-contrib フックなし → 明示収集が必須 |
| NLP | spaCy < 3.6.0 | `hook-spacy.py` で自動収集 + モデルパッケージを `collect_all` で追加 | 既存フックあり |
| NLP Models | en_core_web_sm 3.5.0、en_core_web_trf 3.5.0、en_ud_L1_combined_trf 1.0.2 | `collect_all('model_name')` で datas + hiddenimports を収集 | `collect_all` 実測で各モデル 19〜29 datas |
| DL Framework | thinc（spaCy 依存）、transformers（transformer パイプライン依存） | `hook-thinc.py` で自動収集 | transformers は `collect_all` or hiddenimports 追加が必要な可能性あり |
| Runtime | Python 3.11.9 | `onedir` バンドルの基底ランタイム | `.python-version` でピン済み |

---

## System Flows

### ビルドフロー

```mermaid
sequenceDiagram
    participant Dev as Developer
    participant UV as uv
    participant PyI as PyInstaller
    participant Spec as notebook.spec

    Dev->>UV: uv run pyinstaller notebook.spec
    UV->>PyI: invoke PyInstaller with spec
    PyI->>Spec: execute spec as Python script
    Spec->>Spec: collect_all marimo, models, transformers
    Spec->>PyI: Analysis block with aggregated resources
    PyI->>PyI: PYZ bytecode archive
    PyI->>PyI: EXE executable
    PyI->>PyI: COLLECT onedir bundle
    PyI->>Dev: dist/notebook/notebook
```

### 実行フロー（frozen 環境）

```mermaid
sequenceDiagram
    participant User
    participant EXE as dist/notebook/notebook
    participant Launcher as launcher.py frozen
    participant Marimo as marimo._cli.cli.main
    participant NLP as EnUdL1CombinedTrfParser

    User->>EXE: execute
    EXE->>Launcher: _resolve_base_dir → sys._MEIPASS
    Launcher->>Launcher: _resolve_notebook_path → MEIPASS/notebook.py
    Launcher->>Launcher: sys.argv = [marimo run notebook.py --no-token]
    Launcher->>Marimo: marimo._cli.cli.main()
    Marimo->>Marimo: ast.parse MEIPASS/notebook.py
    Marimo->>User: open browser (localhost)
    User->>Marimo: select folder + Run Analysis
    Marimo->>NLP: spacy.load en_ud_L1_combined_trf
    NLP->>NLP: importlib.import_module via hiddenimports
    NLP->>Marimo: return token_table, freq_table
    Marimo->>User: display freq table + concordance
```

---

## Requirements Traceability

| Requirement | Summary | Components | Interfaces | Flows |
|-------------|---------|------------|------------|-------|
| 1.1 | `src/launcher.py` をエントリポイントに指定 | Analysis Block | scripts パラメータ | ビルドフロー |
| 1.2 | `dist/notebook/` に `onedir` 出力 | EXE / COLLECT Block | name / dest_dir パラメータ | ビルドフロー |
| 1.3 | エラーなくビルド完了 | notebook.spec 全体 | — | ビルドフロー |
| 1.4 | `pathex` に `src/` を追加 | Analysis Block | pathex パラメータ | ビルドフロー |
| 2.1 | `notebook.py` を datas のルートに配置 | PreBuild Helper | datas タプル `('src/notebook.py', '.')` | 実行フロー |
| 2.2 | `en_core_web_sm` を datas に追加 | PreBuild Helper | `collect_all('en_core_web_sm')` | 実行フロー |
| 2.3 | `en_core_web_trf` を datas に追加 | PreBuild Helper | `collect_all('en_core_web_trf')` | 実行フロー |
| 2.4 | `en_ud_L1_combined_trf` を datas に追加 | PreBuild Helper | `collect_all('en_ud_L1_combined_trf')` | 実行フロー |
| 2.5 | frozen 環境で spaCy モデルをロード | PreBuild Helper + hiddenimports | `collect_all` の hiddenimports + `sys._MEIPASS` → `sys.path` 自動追加（PyInstaller onedir） | 実行フロー |
| 3.1 | spaCy・thinc の hiddenimports | PreBuild Helper（既存フック補完） | hiddenimports リスト変数 | — |
| 3.2 | spaCy モデルパッケージの hiddenimports | PreBuild Helper | `collect_all('model')` の hiddenimports | — |
| 3.3 | transformers・torch の hiddenimports | PreBuild Helper | `EXTRA_HIDDEN_IMPORTS`（`collect_all` 不使用） | — |
| 3.4 | hiddenimports を拡張可能なリスト構造で定義 | PreBuild Helper | Python リスト変数 `EXTRA_HIDDEN_IMPORTS` | — |
| 4.1 | `collect_all('marimo')` の呼び出し | PreBuild Helper | `collect_all('marimo')` | ビルドフロー |
| 4.2 | marimo リソースのマージ（`+` 演算子） | Analysis Block | datas / binaries / hiddenimports 引数 | ビルドフロー |
| 4.3 | marimo UI の正常描画 | PreBuild Helper（datas 収集）| — | 実行フロー |
| 5.1 | バンドル済み実行ファイルの起動 | EXE Block + launcher.py | — | 実行フロー |
| 5.2 | フォルダ選択 → 解析実行 | notebook.spec 全体 | — | 実行フロー |
| 5.3 | 開発環境と同一処理結果 | notebook.spec 全体 | — | — |
| 5.4 | `notebook.py` 未検出時の error + exit(1) | launcher.py（実装済み）| — | 実行フロー |

---

## Components and Interfaces

| Component | Domain/Layer | Intent | Req Coverage | Key Dependencies | Contracts |
|-----------|-------------|--------|-------------|------------------|-----------|
| PreBuild Helper | Build / Spec | `collect_all()` 呼び出しでリソースを収集し、各変数に格納 | 2.2〜2.5, 3.1〜3.4, 4.1 | PyInstaller.utils.hooks (P0) | Batch |
| Analysis Block | Build / Spec | scripts / pathex / datas / binaries / hiddenimports を集約して解析 | 1.1, 1.4, 2.1〜2.5, 3.1〜3.4, 4.2 | PreBuild Helper 変数 (P0) | Batch |
| PYZ Block | Build / Spec | Analysis の pure モジュールから bytecode アーカイブを生成 | 1.3 | Analysis (P0) | Batch |
| EXE Block | Build / Spec | PYZ + scripts をリンクして実行ファイルを生成 | 1.2, 1.3, 5.1 | PYZ (P0) | Batch |
| COLLECT Block | Build / Spec | EXE + datas + binaries を `dist/notebook/` に集約 | 1.2, 5.1 | EXE (P0) | Batch |

---

### Build / Spec

#### PreBuild Helper

| Field | Detail |
|-------|--------|
| Intent | ビルド前に `collect_all()` を呼び出し、各パッケージのリソースを変数に格納する |
| Requirements | 2.2, 2.3, 2.4, 2.5, 3.1, 3.2, 3.3, 3.4, 4.1 |

**Responsibilities & Constraints**

- `collect_all('marimo')` / `collect_all('en_core_web_sm')` / `collect_all('en_core_web_trf')` / `collect_all('en_ud_L1_combined_trf')` を呼び出す
- 各呼び出し結果を `datas_<pkg>`, `binaries_<pkg>`, `hiddenimports_<pkg>` 変数に分解して格納する
- **`transformers` は `collect_all` を使用しない**。要件 3.3 は hiddenimports のみを指定しており、`collect_all('transformers')` はモデル設定・tokenizer データ等の大量ファイルを収集してバンドルサイズが 2GB 制限を超過するリスクがある。代わりに `EXTRA_HIDDEN_IMPORTS` に `['transformers', 'torch', 'thinc.backends']` を追加する。
- 追加の hiddenimports を Python リスト変数 `EXTRA_HIDDEN_IMPORTS` で管理し、拡張を容易にする
- `collect_all` の呼び出しは spec ファイルのトップレベル（`Analysis` より前）に配置する

**Dependencies**

- External: `PyInstaller.utils.hooks.collect_all` — リソース収集（P0）

**Contracts**: Batch [x]

##### Batch / Job Contract

- Trigger: `uv run pyinstaller notebook.spec` 実行時に spec ファイルが Python として評価される
- Input / validation: 各パッケージが `.venv/lib/python3.11/site-packages/` にインストール済みであること
- Output / destination: `datas_marimo`、`binaries_marimo`、`hiddenimports_marimo`、`datas_sm`、`hiddenimports_sm`、`datas_trf`、`hiddenimports_trf`、`datas_l1`、`hiddenimports_l1`、`EXTRA_HIDDEN_IMPORTS` リスト変数（`transformers` / `torch` / `thinc.backends` を含む）
- Idempotency & recovery: `collect_all` は冪等。パッケージが未インストールの場合は `ImportError` を raise し、ビルドが失敗する（意図的フェイルファスト）

**Implementation Notes**

- `en_ud_L1_combined_trf`（大文字 `L`）を正確に指定する。小文字 `l` では `ModuleNotFoundError`
- `transformers` は `EXTRA_HIDDEN_IMPORTS = ['transformers', 'torch', 'thinc.backends']` で対応する。実行時に `ModuleNotFoundError` が発生した場合のみ `collect_submodules('transformers')` の追加を検討する（段階的アプローチ）。`collect_all('transformers')` は使用しない（数百 MB のデータファイルを取り込み 2GB 制限超過のリスク）。
- `en_core_web_trf` はソースコードで直接ロードされていないが、`en_ud_L1_combined_trf` の transformer パイプラインが内部依存する可能性があるため含める（詳細は `research.md` 参照）
- **`collect_all()` vs `get_package_path()` の設計判断（Issue 2 対応）**: 要件 AC 2.2〜2.4 は `spacy.util.get_package_path()` の使用を前提に記述されているが、本設計では `collect_all(model_name)` を採用する。理由は `collect_all` が「データファイル（datas）＋ entry point 登録に必要な hidden imports」の両方を収集するのに対し、`get_package_path()` はデータファイルのパスしか返さないためである。`collect_all` が返す datas 宛先はモジュール名（例: `en_core_web_sm`）をキーとしており、spaCy の frozen-mode での `importlib.import_module()` ベースのモデル解決と整合する。ビルド後は `build/notebook/warn-notebook.txt` を確認し、各モデルパッケージのデータが正しく収集されていることを確認すること。

---

#### Analysis Block

| Field | Detail |
|-------|--------|
| Intent | PyInstaller の解析フェーズを設定し、すべてのリソースを集約する |
| Requirements | 1.1, 1.4, 2.1, 4.2 |

**Responsibilities & Constraints**

- `scripts`: `['src/launcher.py']`（エントリポイント）
- `pathex`: `[str(project_root / 'src')]`（`vsf_freq_counter` パッケージ解決のため）
- `datas`: `[('src/notebook.py', '.')] + datas_marimo + datas_sm + datas_trf + datas_l1`
- `binaries`: `binaries_marimo`
- `hiddenimports`: `hiddenimports_marimo + hiddenimports_sm + hiddenimports_trf + hiddenimports_l1 + EXTRA_HIDDEN_IMPORTS`

**Dependencies**

- Inbound: PreBuild Helper 変数（P0）

**Contracts**: Batch [x]

##### Batch / Job Contract

- Trigger: spec ファイル評価時に PreBuild Helper 変数が確定した後に実行
- Input / validation: `scripts` に指定したファイルが存在すること、`pathex` が有効なディレクトリであること
- Output / destination: PyInstaller 内部グラフ（`Analysis` オブジェクト `a`）
- Idempotency & recovery: `build/notebook/` キャッシュが存在する場合は差分のみ再処理

**Implementation Notes**

- `project_root` は `Path(SPEC).parent`（PyInstaller がスペックファイルのパスを `SPEC` 変数として提供）で解決する
- `notebook.py` の datas 宛先は `'.'`（`sys._MEIPASS` 直下）。`launcher.py` の `_resolve_notebook_path()` が `base_dir / 'notebook.py'` で参照する

---

#### EXE Block

| Field | Detail |
|-------|--------|
| Intent | バンドル名・コンソール設定を指定して実行ファイルを生成する |
| Requirements | 1.2, 5.1 |

**Responsibilities & Constraints**

- `name`: `'notebook'`
- `console`: `True`（marimo は CLI として起動するためコンソール必須）
- `debug`: `False`（リリースビルド）
- `strip`: `False`（デバッグシンボル保持でエラー診断を容易にする）

**Contracts**: Batch [x]

**Implementation Notes**

- macOS ではコード署名なしでビルドされるため、`codesign_identity` は省略する
- Windows ビルドでは `icon` パラメータ追加を将来検討

---

#### COLLECT Block

| Field | Detail |
|-------|--------|
| Intent | EXE・datas・binaries を `dist/notebook/` ディレクトリに集約する |
| Requirements | 1.2 |

**Responsibilities & Constraints**

- `name`: `'notebook'`（出力先: `dist/notebook/`）
- EXE・`a.datas`・`a.binaries`・`a.zipfiles` をすべて含める

**Contracts**: Batch [x]

---

## Error Handling

### Error Strategy

spec ファイルはビルド時 Python として実行されるため、エラーは `ImportError`（パッケージ未インストール）または `FileNotFoundError`（スクリプト不在）として顕在化する。フェイルファストを優先し、エラーメッセージに対応する修正方法を含める。

### Error Categories and Responses

| エラー種別 | 発生条件 | 対応 |
|-----------|--------|------|
| `ModuleNotFoundError: en_ud_L1_combined_trf` | モデル未インストール / 名前ミス | `uv sync` を実行。spec 内の名前が大文字 `L1` であることを確認 |
| `FileNotFoundError: src/launcher.py` | エントリポイントが存在しない | `src/launcher.py` の実装を確認 |
| ビルド後 `ImportError` | 実行時に hidden import 不足 | `EXTRA_HIDDEN_IMPORTS` リストに該当モジュールを追加して再ビルド |
| `notebook.py not found` (実行時) | `datas` に `('src/notebook.py', '.')` が未設定 | spec の datas 設定を確認 |

### Monitoring

- ビルド時のログは `build/notebook/warn-notebook.txt` に出力される（PyInstaller 標準）
- 実行時エラーは `launcher.py` の `sys.stderr` 出力および exit code 1 で検出する（`_resolve_notebook_path()` 実装済み）

---

## Testing Strategy

### Unit Tests

spec ファイル自体はビルドツール設定ファイルのため単体テストは不適用。以下のコンポーネントテストで代替する:

- `launcher.py`: `_resolve_base_dir()`・`_resolve_notebook_path()`・`_launch_marimo()` の各関数（既存実装済みで tests に追加すること）

### Integration Tests（手動）

| # | テスト | 確認内容 |
|---|--------|---------|
| 1 | `uv run pyinstaller notebook.spec` | エラーなく完了し `dist/notebook/` が生成される |
| 2 | `dist/notebook/notebook` を実行 | ブラウザが開き marimo UI が表示される |
| 3 | フォルダ選択 → Run Analysis | `.txt` ファイルが処理されて頻度表が表示される |
| 4 | Verb Construction ドロップダウン選択 | コンコーダンスビューにハイライト文が表示される |
| 5 | `notebook.py` を `dist/notebook/` から削除して実行 | stderr にエラーメッセージ、exit code 1 で終了する |

### Performance / Load

- バンドルサイズが 2 GB 以下であることを確認（spaCy transformer モデル込み）
- 初回起動時（spaCy モデルロード含む）が 60 秒以内であることを目安とする

---

## Supporting References

### `notebook.spec` 骨格（参考）

実装時は以下の骨格を起点として詳細なパラメータを追加する:

```
# spec ファイル骨格（疑似コード）
from PyInstaller.utils.hooks import collect_all
from pathlib import Path

project_root = Path(SPEC).parent

# --- PreBuild Helper ---
datas_marimo, binaries_marimo, hiddenimports_marimo = collect_all('marimo')
datas_sm,  _,   hiddenimports_sm  = collect_all('en_core_web_sm')
datas_trf, _,   hiddenimports_trf = collect_all('en_core_web_trf')
datas_l1,  _,   hiddenimports_l1  = collect_all('en_ud_L1_combined_trf')
# transformers は collect_all を使わず hiddenimports のみで対応（バンドルサイズ 2GB 制限超過リスク回避）
EXTRA_HIDDEN_IMPORTS: list[str] = ['transformers', 'torch', 'thinc.backends']

# --- Analysis ---
a = Analysis(
    ['src/launcher.py'],
    pathex=[str(project_root / 'src')],
    datas=[('src/notebook.py', '.')] + datas_marimo + datas_sm + datas_trf + datas_l1,
    binaries=binaries_marimo,
    hiddenimports=hiddenimports_marimo + hiddenimports_sm + hiddenimports_trf
                  + hiddenimports_l1 + EXTRA_HIDDEN_IMPORTS,
)

pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, name='notebook', console=True, debug=False, strip=False)
coll = COLLECT(exe, a.datas, a.binaries, a.zipfiles, name='notebook')
```

> 詳細な調査ログ・アーキテクチャ評価・リスク一覧は `research.md` を参照。
