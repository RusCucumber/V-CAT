# 実装計画: marimo-launcher

## タスク一覧

- [x] 1. pytest パス設定の追加
  - `pyproject.toml` に `[tool.pytest.ini_options]` セクションを追加し、`pythonpath = ["src"]` を設定する
  - これにより `tests/test_launcher.py` が `import launcher` でモジュールを解決できるようになる
  - 既存の pytest 依存（`pytest>=8.4.0`、`pytest-mock>=3.14.1`）はすでに `[dependency-groups]` に存在するため追加不要
  - _Requirements: 5.2_

- [x] 2. launcher.py の実装
- [x] 2.1 実行環境検出とパス解決の実装
  - `sys.frozen` の有無を `getattr(sys, 'frozen', False)` で安全に確認し、実行環境（バンドル / 開発）を判定するヘルパー関数を実装する
  - バンドル環境では `Path(sys._MEIPASS)` を、開発環境では `Path(__file__).parent` をベースディレクトリとして返す
  - ベースディレクトリに `notebook.py` を結合してパスを組み立て、存在確認を行うヘルパー関数を実装する
  - `notebook.py` が存在しない場合は標準エラー出力にパスを含むメッセージを出力し `sys.exit(1)` で終了する
  - トップレベルの import は `sys` と `pathlib.Path` のみとし、サードパーティ依存はこの時点でインポートしない
  - _Requirements: 1.1, 1.2, 1.3, 1.4, 2.1, 2.2, 2.3, 4.1, 4.3_

- [x] 2.2 marimo CLI 起動ロジックとエントリポイントガードの実装
  - `sys.argv` を `['marimo', 'run', str(notebook_path), '--no-token']` に上書きするヘルパー関数を実装する
  - `from marimo._cli.cli import main` を呼び出し直前に実行し、`main()` を呼び出す（PyInstaller hidden imports 対応）
  - ヘルパー関数（`_resolve_base_dir`、`_resolve_notebook_path`、`_launch_marimo`）はモジュールレベルで定義し、呼び出しは `if __name__ == '__main__':` ブロック内に限定する
  - これにより `tests/test_launcher.py` が各関数を `import launcher` 経由で個別にテストできる
  - _Requirements: 3.1, 3.2, 3.3, 3.4, 4.2, 5.1, 5.3_

- [x] 3. ユニットテストの実装
- [x] 3.1 実行環境検出のテスト
  - `sys.frozen = True` かつ `sys._MEIPASS` を任意のパスにモックした状態で、環境検出関数が `Path(sys._MEIPASS)` を返すことを確認する
  - `sys.frozen` 属性が存在しない（開発環境）状態で、環境検出関数が `Path(__file__).parent` に相当するパスを返すことを確認する
  - `pytest monkeypatch` または `unittest.mock.patch` を使用して `sys` 属性をモックする
  - _Requirements: 1.1, 1.2, 1.3, 1.4, 5.2_

- [x] 3.2 パス解決とエラー終了のテスト
  - `notebook.py` が存在する状態で、パス解決関数が正しいフルパスを返すことを確認する
  - `notebook.py` が存在しない状態で `sys.exit(1)` が呼ばれることを `pytest.raises(SystemExit)` で確認する
  - 標準エラー出力にパスを含むエラーメッセージが出力されることを確認する
  - _Requirements: 2.1, 2.2, 2.3_

- [x] 3.3 marimo CLI 起動引数のテスト
  - 起動関数呼び出し後に `sys.argv` が `['marimo', 'run', str(path), '--no-token']` に設定されていることを確認する
  - `marimo._cli.cli.main` を `unittest.mock.patch` でモックし、`main()` が1回呼ばれることを確認する
  - _Requirements: 3.1, 3.2, 3.3, 5.3_
