# 要件ドキュメント

## はじめに

本ドキュメントは、VSF Freq Counter デスクトップアプリの起動エントリポイント `src/launcher.py` の要件を定義する。  
`launcher.py` は PyInstaller でバンドルされた実行ファイルから marimo notebook (`src/notebook.py`) を起動するコンポーネントであり、開発環境・バンドル実行環境の両方で正しく動作することが求められる。

**スコープ外**: `notebook.spec`（PyInstaller 設定ファイル）の作成は Issue #29 で別途対応する。本 spec は `src/launcher.py` の実装のみを対象とする。

**対象 Issue**: [feat] launcher.py (PyInstaller エントリポイント) の実装 (#28)  
**親 Issue**: #25  
**対象ブランチ**: `feat/launcherpy-pyinstaller-entry-point-#28`

---

## 要件

### 要件 1: 実行環境の自動検出

**Objective:** As a エンドユーザー（研究者）, I want バンドル実行ファイルを起動するだけで marimo アプリが立ち上がることを, so that Python 環境を意識せずにツールを使用できる。

#### 受け入れ基準

1. When Launcher が起動されたとき, the Launcher shall `sys.frozen` 属性の有無を確認し、PyInstaller バンドル実行であるかどうかを判定する。
2. When `sys.frozen` が `True` であるとき, the Launcher shall `sys._MEIPASS` をベースディレクトリとして使用する。
3. When `sys.frozen` が存在しない（開発環境）とき, the Launcher shall `__file__` の親ディレクトリをベースディレクトリとして使用する。
4. The Launcher shall `getattr(sys, 'frozen', False)` パターンで属性の有無を安全に確認する。

---

### 要件 2: notebook.py パスの解決

**Objective:** As a エンドユーザー（研究者）, I want バンドル内に含まれる notebook.py が確実に見つかることを, so that どの実行環境でもアプリが正常に起動できる。

#### 受け入れ基準

1. The Launcher shall ベースディレクトリに `notebook.py` を結合することで notebook パスを解決する（`base_dir / 'notebook.py'`）。
2. The Launcher shall `pathlib.Path` を使用してパスを組み立てる。
3. If `notebook.py` がベースディレクトリに存在しないとき, the Launcher shall エラーメッセージを標準エラー出力に出力して終了する。

---

### 要件 3: marimo CLI の起動

**Objective:** As a エンドユーザー（研究者）, I want Launcher が自動的に marimo run コマンドを実行することを, so that 手動でコマンドを入力する必要なくアプリを起動できる。

#### 受け入れ基準

1. When notebook パスが解決されたとき, the Launcher shall `sys.argv` を `['marimo', 'run', str(notebook_path), '--no-token']` に上書きする。
2. The Launcher shall `marimo._cli.cli` モジュールの `main()` 関数を呼び出して marimo を起動する。
3. The Launcher shall `--no-token` オプションを指定し、認証トークンを不要にする。
4. While marimo が実行中のとき, the Launcher shall marimo プロセスの制御を維持し、ユーザーがブラウザで notebook にアクセスできる状態を保つ。

---

### 要件 4: PyInstaller バンドルとの互換性

**Objective:** As a 開発者, I want launcher.py が PyInstaller でバンドルされたときに正しく動作することを, so that エンドユーザーへの配布が可能になる。

**注**: `notebook.spec` の作成・設定は本要件のスコープ外（Issue #29 で対応）。

#### 受け入れ基準

1. The Launcher shall `notebook.py` が `sys._MEIPASS` ディレクトリに展開されることを前提として、バンドル実行時のパスを解決する。
2. The Launcher shall `marimo._cli.cli` の import をエントリポイント内で実行し、PyInstaller の hidden imports 解決をサポートする。
3. The Launcher shall Python 標準ライブラリ（`sys`、`pathlib`）のみをトップレベルで import し、サードパーティ依存は marimo CLI 呼び出し直前に import する。

---

### 要件 5: 開発環境での動作確認

**Objective:** As a 開発者, I want バンドルなしでも launcher.py を直接実行してテストできることを, so that 開発サイクルを高速化できる。

#### 受け入れ基準

1. When `sys.frozen` が存在しない状態で `uv run python src/launcher.py` を実行したとき, the Launcher shall `src/notebook.py` を見つけて marimo を起動する。
2. The Launcher shall 開発環境とバンドル環境でコードの分岐が明確であり、両環境でのパス解決が検証可能である。
3. When 開発環境で起動したとき, the Launcher shall `uv run marimo run src/notebook.py` と同等の動作をする。
