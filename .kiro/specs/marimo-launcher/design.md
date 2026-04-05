# 技術設計ドキュメント: marimo-launcher

## Overview

本フィーチャーは、VSF Freq Counter デスクトップアプリを PyInstaller バンドル実行ファイルとして配布するための起動エントリポイント `src/launcher.py` を提供する。エンドユーザー（研究者）は Python 環境を意識せず、バンドル済み実行ファイルを起動するだけで marimo ノートブックアプリにアクセスできる。

`launcher.py` はバンドル実行環境（`sys.frozen = True`）と開発環境の両方で動作し、実行環境に応じて `notebook.py` のパスを解決したうえで `marimo._cli.cli.main()` を呼び出す。

### Goals

- PyInstaller バンドル実行ファイルからの marimo 起動を実現する
- 開発環境（`uv run python src/launcher.py`）でも同等動作を保証する
- PyInstaller の hidden imports 解決を支援するインポート戦略を実装する

### Non-Goals

- `notebook.spec`（PyInstaller 設定ファイル）の作成（Issue #29 で対応）
- PyInstaller バンドル全体の統合テスト（Issue #29 完了後に実施）
- `notebook.py` のアプリロジックへの変更

---

## Architecture

### Existing Architecture Analysis

- `src/notebook.py` は現在のインタラクティブ起動エントリポイント（`uv run marimo run src/notebook.py`）
- `src/launcher.py` は `notebook.py` を import せず、パス解決と CLI 呼び出しのみを担当する独立スクリプトとして配置する
- `src/vsf_freq_counter/` パッケージとは独立し、ビルドターゲット（`[tool.hatch.build.targets.wheel]`）に含めない

### Architecture Pattern & Boundary Map

```mermaid
graph TB
    User[エンドユーザー] --> BundleExe[バンドル実行ファイル]
    BundleExe --> Launcher[src/launcher.py]
    DevEnv[開発者] --> Launcher
    Launcher --> EnvDetect[実行環境検出\nsys.frozen チェック]
    EnvDetect --> PathResolve[notebook.py パス解決\npathlib.Path]
    PathResolve --> MarimoMain[marimo._cli.cli.main]
    MarimoMain --> NotebookApp[src/notebook.py\nmarimo アプリ]
```

**Architecture Integration**:
- 採用パターン: シンプルスクリプト（エントリポイント）— 依存関係が最小で責務が単一
- 既存パターンの踏襲: `pathlib.Path` の使用（`src/notebook.py` の `processing` セルと同様）
- 新規コンポーネントの理由: `notebook.py` に PyInstaller 検出ロジックを混在させずに責務を分離する
- Steering 準拠: 標準ライブラリ活用、型ヒント付与、`snake_case` ファイル命名

### Technology Stack

| レイヤー | 選択 / バージョン | 本フィーチャーでの役割 | 備考 |
|---------|-----------------|----------------------|------|
| CLI エントリポイント | Python 3.11.9 / stdlib (`sys`, `pathlib`) | 環境検出・パス解決 | トップレベル import は stdlib のみ |
| CLI 実行 | marimo >= 0.22.4 / `marimo._cli.cli` | marimo run コマンド呼び出し | プライベート API。import は呼び出し直前 |
| ビルド / バンドル | PyInstaller >= 6.19.0 | `sys.frozen` / `sys._MEIPASS` の提供元 | `notebook.spec` 設定は Issue #29 |

---

## System Flows

```mermaid
flowchart TD
    Start[launcher.py 起動] --> CheckFrozen{getattr sys.frozen False}
    CheckFrozen -->|True| UseMEIPASS[base_dir = Path sys._MEIPASS]
    CheckFrozen -->|False| UseFile[base_dir = Path __file__ .parent]
    UseMEIPASS --> ResolvePath[notebook_path = base_dir / notebook.py]
    UseFile --> ResolvePath
    ResolvePath --> CheckExists{notebook_path.exists?}
    CheckExists -->|False| ErrorExit[stderr 出力\nsys.exit 1]
    CheckExists -->|True| SetArgv[sys.argv 上書き\nmarimo run path --no-token]
    SetArgv --> ImportCLI[from marimo._cli.cli import main]
    ImportCLI --> RunMain[main 呼び出し]
    RunMain --> MarimoApp[marimo サーバー起動\nブラウザでアクセス可能]
```

**フロー上のキー判断**:
- `getattr(sys, 'frozen', False)` により開発環境での `AttributeError` を防ぐ
- `notebook.py` 不在時は即時終了（`sys.exit(1)`）でユーザーに明示的エラーを提示する
- `marimo._cli.cli` の import を `main()` 呼び出し直前に行うことで PyInstaller の hidden imports 解決を支援する（詳細: `research.md`）

---

## Requirements Traceability

| 要件 | 概要 | コンポーネント | フロー |
|------|------|--------------|-------|
| 1.1 | 起動時に `sys.frozen` を確認 | Launcher | CheckFrozen 分岐 |
| 1.2 | `sys._MEIPASS` をベースディレクトリとして使用 | Launcher | UseMEIPASS ノード |
| 1.3 | `__file__` 親ディレクトリを開発環境ベースに使用 | Launcher | UseFile ノード |
| 1.4 | `getattr(sys, 'frozen', False)` で安全確認 | Launcher | CheckFrozen 条件式 |
| 2.1 | `base_dir / 'notebook.py'` でパス解決 | Launcher | ResolvePath ノード |
| 2.2 | `pathlib.Path` でパス組み立て | Launcher | ResolvePath ノード |
| 2.3 | `notebook.py` 不在時は stderr + 終了 | Launcher | ErrorExit ノード |
| 3.1 | `sys.argv` を `['marimo', 'run', path, '--no-token']` に上書き | Launcher | SetArgv ノード |
| 3.2 | `marimo._cli.cli.main()` 呼び出し | Launcher | RunMain ノード |
| 3.3 | `--no-token` オプション指定 | Launcher | SetArgv ノード |
| 3.4 | marimo プロセスの制御を維持 | Launcher | RunMain（ブロッキング呼び出し） |
| 4.1 | `sys._MEIPASS` からのパス解決 | Launcher | 1.2 と同一 |
| 4.2 | `marimo._cli.cli` import をエントリポイント内で実行 | Launcher | ImportCLI ノード |
| 4.3 | トップレベル import を stdlib のみに限定 | Launcher | ファイル先頭 import 設計 |
| 5.1 | 開発環境で `src/notebook.py` を発見して起動 | Launcher | UseFile + ResolvePath |
| 5.2 | 両環境でのパス解決が検証可能 | Launcher + TestLauncher | 環境分岐が明示的 |
| 5.3 | `uv run marimo run src/notebook.py` と同等動作 | Launcher | SetArgv + RunMain |

---

## Components and Interfaces

### コンポーネント概要

| コンポーネント | レイヤー | 役割 | 要件カバレッジ | 主要依存 (P0/P1) | コントラクト |
|-------------|---------|------|--------------|----------------|------------|
| Launcher | エントリポイント | 環境検出・パス解決・marimo CLI 起動 | 1.1–5.3 全要件 | `sys` P0, `pathlib.Path` P0, `marimo._cli.cli` P0 | Batch |
| TestLauncher | テスト | Launcher のユニットテスト | 5.2 | `pytest`, `unittest.mock` P0 | — |

### Entry Point Layer

#### Launcher

| フィールド | 詳細 |
|----------|------|
| Intent | PyInstaller バンドル実行と開発環境の両方で `notebook.py` を発見し marimo CLI を起動する |
| Requirements | 1.1, 1.2, 1.3, 1.4, 2.1, 2.2, 2.3, 3.1, 3.2, 3.3, 3.4, 4.1, 4.2, 4.3, 5.1, 5.2, 5.3 |

**Responsibilities & Constraints**

- 実行環境（frozen / 開発）を `getattr(sys, 'frozen', False)` で判定し、対応するベースディレクトリを決定する
- `pathlib.Path` を使用して `notebook.py` のフルパスを組み立て、存在を確認する
- `sys.argv` を `['marimo', 'run', str(notebook_path), '--no-token']` に上書きしたうえで `marimo._cli.cli.main()` を呼び出す
- トップレベル import は `sys` と `pathlib.Path` のみ。`marimo._cli.cli` の import は `main()` 呼び出し直前に実行する（PyInstaller hidden imports 対応）
- `notebook.py` が存在しない場合は `sys.stderr` にエラーメッセージを出力し `sys.exit(1)` で終了する

**Dependencies**

- External: `sys` (Python stdlib) — frozen 判定・argv 操作・終了 (P0)
- External: `pathlib.Path` (Python stdlib) — パス組み立て・存在確認 (P0)
- External: `marimo._cli.cli.main` (marimo >= 0.22.4) — marimo run 相当の CLI 実行 (P0)
- Outbound: `src/notebook.py` — 起動対象ファイル（実行時依存、import なし）(P0)

`marimo._cli.cli` はプライベート API。marimo バージョンアップ時に互換性確認が必要（詳細: `research.md`）。

**Contracts**: Batch [x]

##### Batch / Job Contract

- **Trigger**: プロセス起動（バンドル実行ファイルまたは `uv run python src/launcher.py`）
- **Input / validation**:
  - `sys.frozen` 属性の有無（PyInstaller が設定）
  - `sys._MEIPASS` 文字列（frozen 時のみ存在）
  - `src/notebook.py` のファイル存在
- **Output / destination**: `marimo._cli.cli.main()` のブロッキング呼び出し（プロセスが終了するまで制御を保持）
- **Idempotency & recovery**: エラー時は `sys.exit(1)` で終了。リトライ機構なし

##### Service Interface

```python
# src/launcher.py のモジュールレベル実行シーケンス（擬似型定義）

def _resolve_base_dir() -> Path:
    """実行環境を検出しベースディレクトリを返す。"""
    ...

def _resolve_notebook_path(base_dir: Path) -> Path:
    """base_dir / 'notebook.py' を解決して返す。存在しない場合は sys.exit(1)。"""
    ...

def _launch_marimo(notebook_path: Path) -> None:
    """sys.argv を書き換えて marimo._cli.cli.main() を呼び出す。"""
    ...
```

- Preconditions: `sys._MEIPASS` は `sys.frozen == True` 時のみ参照
- Postconditions: `marimo._cli.cli.main()` が呼び出され、marimo サーバーがブロッキング実行される
- Invariants: `notebook.py` が存在しない場合は `main()` を呼び出さない

**Implementation Notes**

- Integration: `notebook.spec`（Issue #29）の `hiddenimports=['marimo._cli.cli']` および `datas=[('src/notebook.py', '.')]` 設定と連携して初めてバンドル実行が完結する
- Validation: `notebook_path.exists()` によるファイル存在確認を `sys.argv` 書き換えより前に実行すること
- Module guard: ヘルパー関数（`_resolve_base_dir`, `_resolve_notebook_path`, `_launch_marimo`）はモジュールレベルで定義し、呼び出しは `if __name__ == '__main__':` ブロック内に限定すること。これにより `tests/test_launcher.py` が各関数を `import launcher` 経由で個別テストできる（`notebook.py` の `if __name__ == "__main__": app.run()` パターンと同様）
- Risks: `marimo._cli.cli` のプライベート API 変更リスク。marimo >= 0.22.4 で確認済み。CI でバージョンアップ時に検証すること

---

## Error Handling

### Error Strategy

失敗を早期検出し、エンドユーザーに明確なメッセージを提示したうえでプロセスを終了する。

### Error Categories and Responses

| エラー種別 | 条件 | 対応 |
|-----------|------|------|
| notebook.py 不在 | `notebook_path.exists()` が False | `sys.stderr` にパスを含むメッセージを出力後 `sys.exit(1)` |
| marimo 起動失敗 | `main()` が例外を送出 | marimo 側の例外をそのまま伝播（launcher は握りつぶさない） |

### Monitoring

デスクトップアプリのため、サーバーサイドモニタリングは不要。起動失敗は stderr 出力で確認可能。

---

## Testing Strategy

### Unit Tests (`tests/test_launcher.py`)

- **frozen 環境でのベースディレクトリ解決**: `sys.frozen = True` かつ `sys._MEIPASS` をモックし、`_resolve_base_dir()` が `Path(sys._MEIPASS)` を返すことを確認
- **開発環境でのベースディレクトリ解決**: `sys.frozen` 属性なしの状態で `_resolve_base_dir()` が `Path(__file__).parent` を返すことを確認
- **notebook.py 不在時のエラー終了**: `notebook_path.exists()` が False の場合に `sys.exit(1)` が呼ばれることを確認
- **sys.argv 上書きの検証**: `_launch_marimo(path)` 呼び出し後に `sys.argv` が `['marimo', 'run', str(path), '--no-token']` に設定されていることを確認
- **marimo._cli.cli.main の呼び出し確認**: `main()` が1回呼ばれることを `unittest.mock.patch` でモックして検証

**テストパターン**: `pytest` + `monkeypatch`（`sys` 属性）または `unittest.mock.patch`。`sys.frozen` / `sys._MEIPASS` / `sys.argv` のモックで完結可能。

**pytest パス設定**: `src/launcher.py` はパッケージに含まれないため、`tests/test_launcher.py` が `import launcher` でモジュールを解決できるよう `pyproject.toml` に以下を追加する：

```toml
[tool.pytest.ini_options]
pythonpath = ["src"]
```

### Integration Tests

PyInstaller バンドル全体の統合テストは Issue #29（`notebook.spec` 作成）完了後に手動実施。
