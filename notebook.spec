# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, copy_metadata

project_root = Path(SPEC).parent  # type: ignore[name-defined]  # noqa: F821

# --- PreBuild Helper ---
datas_marimo, binaries_marimo, hiddenimports_marimo = collect_all("marimo")
datas_sm, _, hiddenimports_sm = collect_all("en_core_web_sm")
datas_trf, _, hiddenimports_trf = collect_all("en_core_web_trf")
datas_l1, _, hiddenimports_l1 = collect_all("en_ud_L1_combined_trf")
datas_vsf, binaries_vsf, hiddenimports_vsf = collect_all("vsf_freq_counter")
datas_spacy_trf, binaries_spacy_trf, hiddenimports_spacy_trf = collect_all("spacy_transformers")
datas_spacy_align, binaries_spacy_align, hiddenimports_spacy_align = collect_all("spacy_alignments")
# spacy_legacy: モジュール + メタデータ（エントリポイント）を含める
# frozen 環境で catalogue が spacy.Tagger.v1 → spacy-legacy.Tagger.v1 のフォールバックを解決するために必要
datas_spacy_legacy, binaries_spacy_legacy, hiddenimports_spacy_legacy = collect_all("spacy_legacy")
datas_pymdownx, binaries_pymdownx, hiddenimports_pymdownx = collect_all("pymdownx")
datas_spacy_legacy_meta = copy_metadata("spacy-legacy")
# transformers は collect_all を使わず hiddenimports のみで対応（バンドルサイズ 2GB 制限超過リスク回避）
EXTRA_HIDDEN_IMPORTS: list[str] = ["transformers", "torch", "thinc.backends"]

all_datas = (
    [("src/notebook.py", ".")]
    + datas_marimo
    + datas_sm
    + datas_trf
    + datas_l1
    + datas_vsf
    + datas_spacy_trf
    + datas_spacy_align
    + datas_spacy_legacy
    + datas_spacy_legacy_meta
    + datas_pymdownx
)
all_binaries = (
    binaries_marimo
    + binaries_vsf
    + binaries_spacy_trf
    + binaries_spacy_align
    + binaries_spacy_legacy
    + binaries_pymdownx
)
all_hiddenimports = (
    hiddenimports_marimo
    + hiddenimports_sm
    + hiddenimports_trf
    + hiddenimports_l1
    + hiddenimports_vsf
    + hiddenimports_spacy_trf
    + hiddenimports_spacy_align
    + hiddenimports_spacy_legacy
    + hiddenimports_pymdownx
    + EXTRA_HIDDEN_IMPORTS
)

# --- Analysis ---
a = Analysis(
    ["src/launcher.py"],
    pathex=[str(project_root / "src")],
    datas=all_datas,
    binaries=all_binaries,
    hiddenimports=all_hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[str(project_root / "rthook_spacy_transformers.py")],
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
