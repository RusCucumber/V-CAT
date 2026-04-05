"""Entry point for launching the marimo notebook application.

Locates notebook.py in both PyInstaller bundled environments and development
environments, then calls marimo._cli.cli.main().
"""

import sys
from pathlib import Path


def _resolve_base_dir() -> Path:
    """Detect the runtime environment and return the base directory.

    Returns:
        Path(sys._MEIPASS) in a frozen (PyInstaller) environment, or the
        parent directory of launcher.py in a development environment.
    """
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent


def _resolve_notebook_path(base_dir: Path) -> Path:
    """Resolve and return base_dir / 'notebook.py'. Exits with code 1 if not found.

    Args:
        base_dir: Base directory to search for notebook.py.

    Returns:
        Absolute path to notebook.py.

    Raises:
        SystemExit: If notebook.py does not exist.
    """
    notebook_path = (base_dir / "notebook.py").resolve()
    if not notebook_path.exists():
        print(f"Error: notebook.py not found: {notebook_path}", file=sys.stderr)
        sys.exit(1)
    return notebook_path


def _launch_marimo(notebook_path: Path) -> None:
    """Rewrite sys.argv and call marimo._cli.cli.main().

    Args:
        notebook_path: Path to the notebook.py to launch.
    """
    sys.argv = ["marimo", "run", str(notebook_path), "--no-token"]
    from marimo._cli.cli import main  # noqa: PLC0415

    main()


if __name__ == "__main__":
    base_dir = _resolve_base_dir()
    notebook_path = _resolve_notebook_path(base_dir)
    _launch_marimo(notebook_path)
