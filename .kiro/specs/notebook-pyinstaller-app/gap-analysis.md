# ギャップ分析: notebook-pyinstaller-app

> 生成日: 2026-04-05  
> フェーズ: gap-analysis  
> 参照: Issue #29、requirements.md

---

## 1. 現状調査

### 実装済みコンポーネント

| コンポーネント | パス | 状態 |
|---|---|---|
| marimo アプリ | `src/notebook.py` | ✅ 実装済み |
| PyInstaller エントリポイント | `src/launcher.py` | ✅ 実装済み |
| 複数ファイル処理 | `src/vsf_freq_counter/pipeline/multi_file_vsf_processor.py` | ✅ 実装済み |
| PyInstaller spec | `notebook.spec` | ❌ **未実装（本フィーチャーのスコープ）** |
| 依存関係 (`pyinstaller>=6.19.0`) | `pyproject.toml` | ✅ dev 依存に追加済み |
| 旧ビルド成果物 | `build/app.app`、`build/app.build`、`build/app.dist` | ⚠️ Nuitka 時代の残骸（`build/` は `.gitignore`）|

### 既存 PyInstaller フック（`_pyinstaller_hooks_contrib`）

PyInstaller 6.19.0 に同梱されている `pyinstaller-hooks-contrib` には以下のフックが存在し、**自動適用**される:

| パッケージ | フック | 内容 |
|---|---|---|
| `spacy` | `hook-spacy.py` | `collect_data_files('spacy')` + `collect_submodules('spacy')` |
| `thinc` | `hook-thinc.py` | `collect_data_files('thinc')` + `collect_submodules('thinc')` |
| `thinc.backends.numpy_ops` | `hook-thinc.backends.numpy_ops.py` | numpy 連携 |
| `marimo` | **なし** | → `collect_all('marimo')` を spec 内で明示する必要あり |

`collect_all('marimo')` 実測値（marimo 0.22.4）:
- `datas`: **1535** エントリ（フロントエンドリソース含む）
- `binaries`: 0
- `hiddenimports`: **475** エントリ

### spaCy モデルパスの実態（重要）

```
en_core_web_sm  → .venv/lib/python3.11/site-packages/en_core_web_sm
en_core_web_trf → .venv/lib/python3.11/site-packages/en_core_web_trf
en_ud_L1_combined_trf → .venv/lib/python3.11/site-packages/en_ud_L1_combined_trf
```

- `spacy.util.get_package_path()` は **大文字小文字を区別**する
- `en_ud_L1_combined_trf`（大文字 `L1`）が正しいパッケージ名
- requirements.md の一部に `en_ud_l1_combined_trf`（小文字 `l1`）と記載されているが、正しくは `en_ud_L1_combined_trf`

---

## 2. 要件フィージビリティ分析

### Requirement 1: spec ファイルの基本構成

| 技術的ニーズ | 現状 | ギャップ |
|---|---|---|
| `src/launcher.py` をエントリポイントに設定 | `launcher.py` 実装済み | **Missing**: spec ファイル自体がない |
| `onedir` 形式の `dist/notebook/` 出力 | PyInstaller 6.19.0 インストール済み | **Missing**: spec 未作成 |
| `pathex` に `src/` を追加 | `pyproject.toml` の `pythonpath = ["src"]` がパターンを示す | **Missing**: spec での明示設定 |

### Requirement 2: データファイルの同梱

| 技術的ニーズ | 現状 | ギャップ |
|---|---|---|
| `notebook.py` を `datas` 経由でバンドル内 `.` に配置 | `src/notebook.py` 実装済み | **Missing**: spec の datas 設定 |
| 3 spaCy モデルを `datas` に追加 | モデルは `.venv/site-packages/` にインストール済み | **Missing**: spec の datas 設定 |
| `sys._MEIPASS` 配下からモデルロード | `launcher.py` は `sys.frozen` / `sys._MEIPASS` 対応済み | **Constraint**: `spacy.load()` がモデルを `sys._MEIPASS` から探せるか確認が必要（後述） |

**制約: spaCy モデルのロード方法**  
`notebook.py` の `imports` セル（`load_pipeline()`）は `VerbTypeTaggedVSFConstructor()` 経由で spaCy モデルをロードする。バンドル環境では `sys._MEIPASS` にモデルが展開されるが、`spacy.load()` はパッケージとしてインストールされたモデルを探すため、バンドル環境での動作確認が必要。

→ **Research Needed**: `spacy.load()` にモデル名（例: `'en_ud_L1_combined_trf'`）を渡した場合、`sys._MEIPASS` 配下から正しく探せるかは設計フェーズで確認。

### Requirement 3: 隠れインポートの宣言

| 技術的ニーズ | 現状 | ギャップ |
|---|---|---|
| `spacy`・`thinc` の hiddenimports | `hook-spacy.py`・`hook-thinc.py` が自動適用 | ⚠️ 既存フックが `collect_submodules` で網羅するが、明示宣言との重複は無害 |
| `transformers`・`torch` の hiddenimports | 既存フックなし（`transformers` は `en_core_web_trf` が依存） | **Missing**: 明示的な hiddenimports 追加が必要な可能性 |
| 拡張可能な Python リスト構造 | — | **Missing**: spec 内での変数定義 |

### Requirement 4: marimo リソースの収集

| 技術的ニーズ | 現状 | ギャップ |
|---|---|---|
| `collect_all('marimo')` の呼び出し | hooks-contrib に marimo フックなし | **Missing**: spec 内での明示収集 |
| datas_marimo / binaries_marimo / hiddenimports_marimo のマージ | — | **Missing**: spec 内での `+` 演算子による結合 |

### Requirement 5: ビルド検証と動作確認

| 技術的ニーズ | 現状 | ギャップ |
|---|---|---|
| `dist/notebook/notebook` の起動確認 | — | **Missing**: spec 作成後にビルドと動作検証が必要 |
| `--no-token` フラグでのブラウザ起動 | `launcher.py` に `--no-token` 実装済み | ✅ launcher 側は対応済み |
| `notebook.py` 未検出時の error + exit(1) | `launcher.py` に `_resolve_notebook_path()` 実装済み | ✅ launcher 側は対応済み |

---

## 3. 実装アプローチ評価

### Option A: 既存コンポーネントを拡張

**適用可否**: ❌ 非該当  
`notebook.spec` は新規ファイルであり、既存コンポーネントへの追記では実現不可。

### Option B: 新規コンポーネントとして作成（**推奨**）

プロジェクトルートに `notebook.spec` を新規作成する。これはビルドツール専用の設定ファイルであり、アプリケーションコードとは明確に分離される。

**構成の骨格**:

```python
# notebook.spec の構成要素
from PyInstaller.utils.hooks import collect_all
import spacy

# 1. marimo リソース収集
datas_marimo, binaries_marimo, hiddenimports_marimo = collect_all('marimo')

# 2. spaCy モデル datas
spacy_model_datas = [
    (str(spacy.util.get_package_path('en_core_web_sm')), 'en_core_web_sm'),
    (str(spacy.util.get_package_path('en_core_web_trf')), 'en_core_web_trf'),
    (str(spacy.util.get_package_path('en_ud_L1_combined_trf')), 'en_ud_L1_combined_trf'),
]

# 3. Analysis ブロック
a = Analysis(
    ['src/launcher.py'],
    pathex=['src'],
    datas=[('src/notebook.py', '.')] + spacy_model_datas + datas_marimo,
    binaries=binaries_marimo,
    hiddenimports=hiddenimports_marimo + [...追加分...],
    ...
)
```

**Trade-offs**:
- ✅ 責務が明確（ビルド設定ファイルとして独立）
- ✅ プロジェクトルートへの配置がスタンダードな慣習に沿う
- ✅ `.gitignore` の `build/` ルールと整合（spec 自体は追跡対象）
- ❌ spec ファイルの構文は Python ではあるが PyInstaller 固有の制約が多い

### Option C: ハイブリッドアプローチ

**適用可否**: ❌ 非該当  
単一ファイル作成のみのため不要。

---

## 4. リスクと注意事項

### 4-1. spaCy モデルのバンドル後ロード（Risk: **High**）

`spacy.load('en_ud_L1_combined_trf')` は通常 `importlib.import_module()` でパッケージとして解決する。PyInstaller バンドル環境では `sys.modules` へのパッケージ登録方法が異なるため、`datas` でファイルを同梱するだけでは `spacy.load()` が失敗する可能性がある。

**対策候補**（設計フェーズで確認）:
1. `collect_all('en_ud_L1_combined_trf')` を使用し `hiddenimports` に追加
2. ランタイムフック（`hook-en_ud_L1_combined_trf.py`）を作成
3. `spacy.load()` の代わりにモデルディレクトリパスを直接渡す（`spacy.load(Path(sys._MEIPASS) / 'en_ud_L1_combined_trf')`）

### 4-2. marimo の動的コード実行（Risk: **Medium**）

marimo は `ast.parse()` / `inspect.getsource()` を内部で使用（53 箇所確認）。PyInstaller はソースを `.pyc` にコンパイルするが、`notebook.py` を `datas` にソースとして同梱することで marimo はこれを直接読むため問題は回避できる見込み。ただし `@mo.persistent_cache` 等の動的コードが冷凍環境で正常動作するかは検証が必要。

### 4-3. バンドルサイズ（Risk: **Low**）

spaCy transformer モデル込みで **1〜2 GB** になる見込み（plan.md より）。ビルドプロセス自体のリスクは低いが、配布媒体の選択に影響する。

### 4-4. モデル名の大文字区別（Risk: **Low**）

`spacy.util.get_package_path()` は大文字小文字を区別する。`en_ud_L1_combined_trf`（大文字 `L1`）が正しい。requirements.md の一部記述（`en_ud_l1_combined_trf`）は設計フェーズで修正する。

---

## 5. 実装複雑度・リスク評価

| 指標 | 評価 | 理由 |
|---|---|---|
| **Effort** | **M**（3〜7 日） | spec 自体は 1 ファイルだが、spaCy モデルのバンドル後ロード確認・marimo 動作検証にトライアンドエラーが伴う |
| **Risk** | **Medium** | spaCy + transformer バンドルのパターンは既存事例があるが、marimo + PyInstaller の組み合わせは事例が少ない |

---

## 6. 設計フェーズへの引き継ぎ事項

### 優先的に決定すべき事項

1. **spaCy モデルのバンドル後ロード方法** — `collect_all` vs ランタイムフック vs パス直渡しの選択
2. **`en_ud_L1_combined_trf` の `hiddenimports` 追加** — `collect_all` での収集エントリ数確認
3. **モデル名の大文字区別** — spec 内で `'en_ud_L1_combined_trf'`（大文字）を使用することを明記

### Research Needed（設計フェーズで調査）

- `spacy.load()` が PyInstaller 冷凍環境で `sys._MEIPASS` 配下のモデルを解決できるかの動作確認
- marimo 0.22.4 + PyInstaller 6.19.0 の既知の互換性問題の有無
- `transformers`・`torch` のバンドルに必要な追加 hiddenimports（`collect_all('transformers')` が必要か）

---

## 7. 推奨

**Option B（新規ファイル作成）** を採用し、以下の優先順位で設計を進める:

1. `notebook.spec` の基本骨格（Analysis / PYZ / EXE / COLLECT ブロック）を確定
2. spaCy モデルのロード方法を設計フェーズで検証・決定
3. `collect_all('marimo')` + spaCy モデル datas + launcher エントリポイントの組み合わせをベースラインとして実装
4. ビルド後の動作確認で隠れインポートを必要に応じて追加
