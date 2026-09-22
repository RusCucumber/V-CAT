# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

project_root = Path(SPEC).parent  # type: ignore[name-defined]  # noqa: F821

# --- PreBuild Helper ---
datas_marimo, binaries_marimo, hiddenimports_marimo = collect_all("marimo")
# pymdownx: marimo が mo.md() を Python-Markdown 経由で描画する際に必要
# 拡張が文字列名で動的ロードされるため PyInstaller の静的解析では収集されない
datas_pymdownx, binaries_pymdownx, hiddenimports_pymdownx = collect_all("pymdownx")

all_datas = (
    [
        ("scripts/build_manual_dataset/01_annotate.py", "."),
    ]
    + datas_marimo
    + datas_pymdownx
)
all_binaries = binaries_marimo + binaries_pymdownx
all_hiddenimports = hiddenimports_marimo + hiddenimports_pymdownx + [
    # 01_annotate.py は datas としてバンドルされるため Analysis が import 文を走査しない。
    # ノートブックが直接 import するモジュールはすべてここで明示する必要がある
    "pandas",
    # collect_all は使わない: vsf_freq_counter パッケージ全体を静的収集すると
    # pipeline/ 配下 (spacy 依存) まで拾ってしまうため、実際に使うモジュールのみ明示する
    "vsf_freq_counter",
    "vsf_freq_counter.common",
    "vsf_freq_counter.common.eval",
    "vsf_freq_counter.common.type_checker",
    "vsf_freq_counter.common.value_checker",
]

# --- Analysis ---
a = Analysis(
    ["src/annotate_launcher.py"],
    pathex=[str(project_root / "src")],
    datas=all_datas,
    binaries=all_binaries,
    hiddenimports=all_hiddenimports,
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
    name="vsf-annotator",
    console=True,
    debug=False,
    strip=False,
)

coll = COLLECT(
    exe,
    a.datas,
    a.binaries,
    a.zipfiles,
    name="vsf-annotator",
)
