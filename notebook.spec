# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

project_root = Path(SPEC).parent  # type: ignore[name-defined]  # noqa: F821

# --- PreBuild Helper ---
datas_marimo, binaries_marimo, hiddenimports_marimo = collect_all("marimo")
datas_sm, _, hiddenimports_sm = collect_all("en_core_web_sm")
datas_trf, _, hiddenimports_trf = collect_all("en_core_web_trf")
datas_l1, _, hiddenimports_l1 = collect_all("en_ud_L1_combined_trf")
# transformers は collect_all を使わず hiddenimports のみで対応（バンドルサイズ 2GB 制限超過リスク回避）
EXTRA_HIDDEN_IMPORTS: list[str] = ["transformers", "torch", "thinc.backends"]

# --- Analysis ---
a = Analysis(
    ["src/launcher.py"],
    pathex=[str(project_root / "src")],
    datas=[("src/notebook.py", ".")] + datas_marimo + datas_sm + datas_trf + datas_l1,
    binaries=binaries_marimo,
    hiddenimports=hiddenimports_marimo + hiddenimports_sm + hiddenimports_trf + hiddenimports_l1 + EXTRA_HIDDEN_IMPORTS,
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
    exclude_binaries=True,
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
