"""marimo ノートブックアプリの起動エントリポイント。

PyInstaller バンドル実行環境と開発環境の両方で notebook.py を発見し、
marimo._cli.cli.main() を呼び出す。
"""

import sys
from pathlib import Path


def _resolve_base_dir() -> Path:
    """実行環境を検出しベースディレクトリを返す。

    Returns:
        frozen 環境では Path(sys._MEIPASS)、開発環境では launcher.py の親ディレクトリ。
    """
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent


def _resolve_notebook_path(base_dir: Path) -> Path:
    """base_dir / 'notebook.py' を解決して返す。存在しない場合は sys.exit(1)。

    Args:
        base_dir: notebook.py を探すベースディレクトリ。

    Returns:
        notebook.py の絶対パス。

    Raises:
        SystemExit: notebook.py が存在しない場合。
    """
    notebook_path = (base_dir / "notebook.py").resolve()
    if not notebook_path.exists():
        print(f"エラー: notebook.py が見つかりません: {notebook_path}", file=sys.stderr)
        sys.exit(1)
    return notebook_path


def _launch_marimo(notebook_path: Path) -> None:
    """sys.argv を書き換えて marimo._cli.cli.main() を呼び出す。

    Args:
        notebook_path: 起動する notebook.py のパス。
    """
    sys.argv = ["marimo", "run", str(notebook_path), "--no-token"]
    from marimo._cli.cli import main  # noqa: PLC0415

    main()


if __name__ == "__main__":
    base_dir = _resolve_base_dir()
    notebook_path = _resolve_notebook_path(base_dir)
    _launch_marimo(notebook_path)
