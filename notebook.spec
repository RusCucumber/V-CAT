# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

project_root = Path(SPEC).parent  # type: ignore[name-defined]  # noqa: F821

# --- PreBuild Helper ---
datas_marimo, binaries_marimo, hiddenimports_marimo = collect_all("marimo")

# --- Analysis ---
a = Analysis(
    ["src/launcher.py"],
    pathex=[str(project_root / "src")],
    datas=datas_marimo,
    binaries=binaries_marimo,
    hiddenimports=hiddenimports_marimo,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    name="notebook",
    console=True,
    debug=False,
    strip=False,
)

coll = COLLECT(
    exe,
    a.datas,
    a.binaries,
    a.zipfiles,
    name="notebook",
)
