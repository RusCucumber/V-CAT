# ギャップ分析: marimo-launcher

## 分析概要

| 項目 | 内容 |
|------|------|
| 対象フィーチャー | `marimo-launcher` (`src/launcher.py` のみ) |
| 分析日 | 2026-04-05 |
| 対象 Issue | #28 |
| スコープ外 | `notebook.spec` の作成（Issue #29 で別途対応） |
| 現行ブランチ | `feat/launcherpy-pyinstaller-entry-point-#28` |

---

## 1. 現状調査

### 既存アセット

| ファイル | 状態 | 備考 |
|---------|------|------|
| `src/launcher.py` | **不在** | 本フィーチャーで新規作成が必要 |
| `notebook.spec` | **不在** | スコープ外（Issue #29） |
| `src/notebook.py` | 存在・実装済み | marimo アプリ本体。`if __name__ == "__main__": app.run()` を持つ |
| `tests/test_notebook.py` | 存在・実装済み | `highlight_sentence`, `build_concordance_html` のテストを含む |
| `pyproject.toml` | 存在 | `marimo>=0.22.4` は本番依存に存在。`pyinstaller` は不在（Issue #29 スコープ） |

### 確認されたアーキテクチャパターン

- **エントリポイント**: `src/notebook.py` の `if __name__ == "__main__": app.run()` が現在のインタラクティブ起動パターン
- **テスト配置**: `tests/test_{module}.py` 形式、`from src.notebook import ...` のように `src.` プレフィックス付き import
- **パッケージ構成**: `src/vsf_freq_counter/` のみがビルド対象。`src/launcher.py` はパッケージ外のスクリプト扱い
- **標準ライブラリ活用**: `pathlib.Path` は `src/notebook.py` の `processing` セル内でも使用済み

---

## 2. 要件とコードのギャップ分析

### 要件 1: 実行環境の自動検出

| 技術要素 | 現状 | ギャップ種別 |
|---------|------|------------|
| `sys.frozen` 判定ロジック | 不在 | **Missing** — `launcher.py` 自体が存在しない |
| `getattr(sys, 'frozen', False)` パターン | 不在 | **Missing** |
| `sys._MEIPASS` アクセス | 不在 | **Missing** |

### 要件 2: notebook.py パスの解決

| 技術要素 | 現状 | ギャップ種別 |
|---------|------|------------|
| `pathlib.Path` 利用 | 標準ライブラリ。`src/notebook.py` 内でも使用済み | 問題なし |
| `base_dir / 'notebook.py'` によるパス結合 | 不在 | **Missing** |
| `notebook.py` 存在確認 + エラー処理 | 不在 | **Missing** |

### 要件 3: marimo CLI の起動

| 技術要素 | 現状 | ギャップ種別 |
|---------|------|------------|
| `sys.argv` 上書き | 不在 | **Missing** |
| `--no-token` オプション | 不在 | **Missing** |
| **`marimo._cli.cli.main` のインポートパス** | インストール済み marimo 0.22.4 で確認済み | **Constraint（要注意）** |

> **重要**: Issue #28 および `plan.md` は `from marimo._cli.main import main` と記載しているが、
> marimo 0.22.4 には `marimo._cli.main` モジュールが**存在しない**。
> 正しいインポートパスは `from marimo._cli.cli import main` である（実装時に修正必須）。

### 要件 4: PyInstaller バンドルとの互換性

| 技術要素 | 現状 | ギャップ種別 |
|---------|------|------------|
| `sys._MEIPASS` からのパス解決（コード実装） | 不在 | **Missing** |
| `marimo._cli.cli` import のエントリポイント内配置 | 不在 | **Missing** |
| トップレベル import を標準ライブラリのみに限定 | 不在 | **Missing** |
| `notebook.spec` の `datas` / `hiddenimports` 設定 | スコープ外 | Issue #29 で対応 |

### 要件 5: 開発環境での動作確認

| 技術要素 | 現状 | ギャップ種別 |
|---------|------|------------|
| 開発環境でのパス解決（`__file__` 基準） | 不在 | **Missing** |
| `tests/test_launcher.py` | 不在 | **Missing** |

---

## 3. 実装アプローチの選択肢

### Option A: 既存コンポーネントの拡張
**適用不可**: `launcher.py` は独立したエントリポイントであり、`notebook.py` や既存モジュールに統合する合理的な理由がない。

### Option B: 新規コンポーネントの作成 ✅ 推奨

**作成対象**:
- `src/launcher.py` — PyInstaller エントリポイント（新規、~20行）
- `tests/test_launcher.py` — launcher のユニットテスト（新規）

**統合ポイント**:
- `src/notebook.py` は `datas` としてバンドルされる前提（`notebook.spec` 側で設定、Issue #29）
- `launcher.py` は `notebook.py` の内容を import しない。パス解決と CLI 起動のみ

**責務の境界**:
- `launcher.py`: 実行環境検出・パス解決・marimo CLI 呼び出し のみ
- `notebook.py`: marimo アプリロジック（変更不要）
- `notebook.spec`: バンドル設定（スコープ外）

**トレードオフ**:
- ✅ 責務が明確に分離される
- ✅ `sys.frozen` / `sys._MEIPASS` を `unittest.mock.patch` でモックしてテスト可能
- ✅ `notebook.py` に変更が不要
- ❌ PyInstaller frozen バイナリの完全な動作確認は `notebook.spec`（Issue #29）完成後に手動実施が必要

### Option C: ハイブリッドアプローチ
**不要**: スコープが明確で新規作成のみで完結できる。

---

## 4. 複雑性とリスク評価

| 項目 | 評価 | 根拠 |
|------|------|------|
| **実装工数** | S (1〜3日) | `launcher.py` 本体は ~20行。テストも `sys` モジュールのモックで完結 |
| **リスク** | Low | `launcher.py` 単体はシンプル。`marimo._cli.cli` の正しいパスは確認済み。PyInstaller バンドル全体のリスクは Issue #29 スコープ |

---

## 5. 設計フェーズへの推奨事項

### 必須対応
1. **`marimo._cli.main` → `marimo._cli.cli`**: 実装時に `from marimo._cli.cli import main` を使用すること

### 設計フェーズで確定すべき事項
2. **エラー出力の形式**: `notebook.py` が見つからない場合の `sys.stderr` 出力とプロセス終了コード（`sys.exit(1)` 等）
3. **テスト戦略**: `sys` モジュールの属性（`frozen`, `_MEIPASS`, `argv`）を `monkeypatch` または `unittest.mock.patch` でモックするアプローチ

### スコープ外（Issue #29 に委譲）
- `pyproject.toml` への `pyinstaller>=6.0` 追加
- `notebook.spec` の `datas` / `hiddenimports` / `collect_all('marimo')` 設定
- PyInstaller frozen バイナリの統合テスト
