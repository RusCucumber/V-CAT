"""annotate_launcher.py のユニットテスト"""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

import annotate_launcher


class TestResolveBaseDir:
    """_resolve_base_dir のテスト"""

    def test_frozen_env_returns_meipass(self, tmp_path: Path) -> None:
        """frozen 環境では sys._MEIPASS を返す"""
        with patch.object(sys, "frozen", True, create=True), patch.object(sys, "_MEIPASS", str(tmp_path), create=True):
            result = annotate_launcher._resolve_base_dir()
            assert result == Path(str(tmp_path))

    def test_dev_env_returns_file_parent(self) -> None:
        """開発環境では annotate_launcher.py の親ディレクトリを返す"""
        # sys.frozen 属性が存在しない状態を保証する
        frozen_existed = hasattr(sys, "frozen")
        if frozen_existed:
            original = sys.frozen  # type: ignore[attr-defined]
            delattr(sys, "frozen")
        try:
            result = annotate_launcher._resolve_base_dir()
            expected = Path(annotate_launcher.__file__).resolve().parent  # type: ignore[type-var]
            assert result == expected
        finally:
            if frozen_existed:
                sys.frozen = original  # type: ignore[attr-defined]


class TestResolveNotebookPath:
    """_resolve_notebook_path のテスト"""

    def test_returns_path_when_notebook_exists(self, tmp_path: Path) -> None:
        """01_annotate.py が存在する場合は正しいパスを返す"""
        notebook = tmp_path / "01_annotate.py"
        notebook.touch()

        result = annotate_launcher._resolve_notebook_path(tmp_path)
        assert result == notebook

    def test_exits_when_notebook_missing(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        """01_annotate.py が存在しない場合は stderr 出力後 sys.exit(1) する"""
        with pytest.raises(SystemExit) as exc_info:
            annotate_launcher._resolve_notebook_path(tmp_path)

        assert exc_info.value.code == 1
        captured = capsys.readouterr()
        assert str(tmp_path / "01_annotate.py") in captured.err


class TestLaunchMarimo:
    """_launch_marimo のテスト"""

    def test_argv_is_overwritten(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """sys.argv が ['marimo', 'run', path, '--no-token'] に上書きされる"""
        # _launch_marimo はプロセスグローバルの sys.argv を書き換えるため、
        # monkeypatch でテスト終了時に元の値へ復元されるようにする
        monkeypatch.setattr(sys, "argv", list(sys.argv))
        notebook = tmp_path / "01_annotate.py"
        with patch("marimo._cli.cli.main"):
            annotate_launcher._launch_marimo(notebook)
        assert sys.argv == ["marimo", "run", str(notebook), "--no-token"]

    def test_marimo_main_called_once(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """marimo._cli.cli.main が1回呼ばれる"""
        monkeypatch.setattr(sys, "argv", list(sys.argv))
        notebook = tmp_path / "01_annotate.py"
        with patch("marimo._cli.cli.main") as mock_main:
            annotate_launcher._launch_marimo(notebook)
        mock_main.assert_called_once()
