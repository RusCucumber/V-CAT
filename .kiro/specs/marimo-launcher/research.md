# リサーチ & 設計判断: marimo-launcher

---
**Purpose**: `src/launcher.py` 設計フェーズにおける調査記録と判断根拠

---

## Summary
- **Feature**: `marimo-launcher`
- **Discovery Scope**: Simple Addition（新規スクリプト1ファイル）
- **Key Findings**:
  - `marimo._cli.cli.main` が正しいインポートパス（`marimo._cli.main` は存在しない）
  - PyInstaller frozen 実行の標準検出パターンは `getattr(sys, 'frozen', False)` + `sys._MEIPASS`
  - PyInstaller との互換性確保のため、サードパーティ import はトップレベルに置かず、CLI 呼び出し直前に行う必要がある

---

## Research Log

### marimo CLI の内部インポートパス確認

- **Context**: requirements.md および Issue #28 の plan では `from marimo._cli.main import main` と記載されているが、gap-analysis.md で矛盾が指摘されていた
- **Sources Consulted**: gap-analysis.md（marimo 0.22.4 インストール済み環境で確認済み）
- **Findings**:
  - marimo 0.22.4 には `marimo._cli.main` モジュールは存在しない
  - 正しいパスは `marimo._cli.cli` モジュールの `main` 関数
- **Implications**: 設計・実装で `from marimo._cli.cli import main` を使用すること

### PyInstaller frozen 実行の環境検出パターン

- **Context**: バンドル実行環境と開発環境でのパス解決方法を確定する必要がある
- **Sources Consulted**: PyInstaller 公式ドキュメント（Runtime Information）、既存コミュニティパターン
- **Findings**:
  - `sys.frozen` 属性は PyInstaller バンドル実行時に設定される（開発環境では存在しない）
  - `getattr(sys, 'frozen', False)` で安全に確認可能
  - `sys._MEIPASS` は PyInstaller が一時展開ディレクトリへのパスを格納する属性
  - 開発環境では `Path(__file__).parent` がスクリプトの配置ディレクトリになる
- **Implications**: 要件 1.4 の `getattr` パターンを設計の標準として採用

### PyInstaller hidden imports と import 配置戦略

- **Context**: 要件 4.3 でトップレベル import を標準ライブラリのみに限定する理由を確認
- **Sources Consulted**: gap-analysis.md、PyInstaller hidden imports ドキュメント
- **Findings**:
  - PyInstaller は静的解析でモジュール依存を収集するが、`marimo._cli.cli` は内部プライベートモジュールのため hidden imports として明示指定が必要
  - エントリポイント内で `from marimo._cli.cli import main` を動的 import することで、`notebook.spec` の `hiddenimports=['marimo._cli.cli']` 設定とセットで解決できる
  - `sys` と `pathlib` は Python 標準ライブラリのため PyInstaller が自動解決する
- **Implications**: `launcher.py` トップレベルは `sys` と `pathlib.Path` のみ。`marimo._cli.cli` import は `main()` 呼び出し直前に実行

---

## Architecture Pattern Evaluation

| オプション | 説明 | 強み | リスク・制約 | 結論 |
|-----------|------|------|------------|------|
| 新規スクリプト（推奨） | `src/launcher.py` を独立スクリプトとして新規作成 | 責務が明確。`notebook.py` に変更不要。テスト可能 | PyInstaller バンドル全体テストは Issue #29 完了後 | **採用** |
| `notebook.py` に統合 | `notebook.py` の `__main__` ブロックに frozen 判定を追加 | ファイル数を増やさない | marimo アプリとエントリポイントの責務混在。PyInstaller のエントリポイント設計に反する | 不採用 |

---

## Design Decisions

### Decision: `marimo._cli.cli.main` をダイレクト呼び出しする

- **Context**: バンドル実行ファイルから marimo を起動する方法として、サブプロセス vs プロセス内呼び出しを選択する必要がある
- **Alternatives Considered**:
  1. `subprocess.run(['marimo', 'run', ...])` — 外部プロセス起動
  2. `sys.argv` 書き換え + `marimo._cli.cli.main()` — プロセス内呼び出し
- **Selected Approach**: Option 2（`sys.argv` 書き換え + `main()` 直接呼び出し）
- **Rationale**: PyInstaller バンドル内では外部 `marimo` コマンドが利用できない環境も想定される。`main()` を直接呼び出すことで、バンドル内の marimo ライブラリを確実に使用できる
- **Trade-offs**: `marimo._cli.cli` はプライベート API のため将来変更リスクがあるが、marimo の公開 CLI が同等の呼び出し方法を提供していないため許容
- **Follow-up**: marimo バージョンアップ時に `marimo._cli.cli.main` の存在を確認すること

### Decision: `notebook.py` 存在確認とエラー終了

- **Context**: `notebook.py` がベースディレクトリに存在しない場合の挙動を定義する
- **Alternatives Considered**:
  1. 例外を raise してトレースバックを表示
  2. `sys.stderr` にメッセージを出力して `sys.exit(1)` で終了
- **Selected Approach**: Option 2
- **Rationale**: エンドユーザー（研究者）向けのデスクトップアプリであり、技術的なトレースバックよりも明確なエラーメッセージが適切
- **Trade-offs**: スタックトレース情報が失われるが、対象ユーザーには不要

---

## Risks & Mitigations

- `marimo._cli.cli` がプライベート API である — marimo バージョン固定（`>=0.22.4`）と CI でのバージョンアップ監視で対応
- PyInstaller frozen バイナリの完全テストが本 spec スコープ外 — `tests/test_launcher.py` で `sys` 属性モックによる単体テストを実施。統合テストは Issue #29 完了後に実施
- `sys._MEIPASS` が存在しない PyInstaller バージョンへの対応 — PyInstaller 5.x 以降では `sys._MEIPASS` は標準的に使用可能。`pyinstaller>=6.19.0` が `pyproject.toml` に固定済み

---

### pytest `pythonpath` 設定の必要性

- **Context**: `src/launcher.py` は `src/vsf_freq_counter/` パッケージに含まれないため、`tests/test_launcher.py` が `import launcher` を実行する際に Python がモジュールを発見できない
- **Sources Consulted**: pyproject.toml（`[tool.hatch.build.targets.wheel]` の `packages = ["src/vsf_freq_counter"]` を確認）、pytest ドキュメント（`pythonpath` 設定）
- **Findings**:
  - `pyproject.toml` に `[tool.pytest.ini_options]` セクションが存在しないため、`src/` がパス検索対象に含まれていない
  - pytest 7.0+ では `pythonpath = ["src"]` を `pyproject.toml` に追加するだけで解決できる
  - `conftest.py` で `sys.path.insert` する方法もあるが、`pyproject.toml` 設定の方が明示的かつ再現性が高い
- **Implications**: 実装時に `pyproject.toml` へ `[tool.pytest.ini_options] pythonpath = ["src"]` を追加すること。テスト戦略セクションに明記済み

### Steering tech.md の Build Tool 不整合

- **Context**: steering/tech.md が "Build Tool: Nuitka" と記載していたが、本 spec および Issue #28/#29 は PyInstaller を採用している
- **Resolution**: tech.md を "PyInstaller >= 6.19.0（Nuitka および Flet は廃止済み）" に更新済み

---

## References

- [PyInstaller Runtime Information](https://pyinstaller.org/en/stable/runtime-information.html) — `sys.frozen` と `sys._MEIPASS` の公式説明
- gap-analysis.md — `marimo._cli.cli.main` パスの確認と実装アプローチの選択
