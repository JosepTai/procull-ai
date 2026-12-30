# -*- mode: python ; coding: utf-8 -*-
"""Cross-platform PyInstaller spec file for ProCull AI Desktop App (Linux, Windows .exe, macOS .app)."""

import os
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

project_root = Path(SPECPATH)
windowed_mode = os.environ.get("PROCULL_WINDOWED", "0") == "1"

datas = []
binaries = []
hiddenimports = [
    "piexif",
    "rawpy",
    "cv2",
    "PIL._tkinter_finder",
]

# Bundle ProCull AI icon assets
icon_png = project_root / "assets" / "icon.png"
icon_ico = project_root / "assets" / "icon.ico"
if icon_png.exists():
    datas.append((str(icon_png), "assets"))
if icon_ico.exists():
    datas.append((str(icon_ico), "assets"))

# Bundle OpenCV Haar cascade XML files (used by automatic face/eye detector)
datas += collect_data_files("cv2", includes=["data/*.xml"])

# Bundle rawpy + LibRaw native libraries
binaries += collect_dynamic_libs("rawpy")
hiddenimports += collect_submodules("rawpy")

# Exclude heavy unused modules to keep the desktop app lean and fast
excludes = [
    "matplotlib",
    "tkinter",
    "IPython",
    "jupyter",
    "pytest",
    "scipy",
    "PySide6.QtWebEngine",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtQuick",
    "PySide6.QtQml",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtLocation",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtSql",
    "PySide6.QtTest",
]

a = Analysis(
    ["main.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=1,
)

# Defensively exclude any Qt5 binaries/plugins that non-headless OpenCV wheels might inject
a.binaries = [
    b for b in a.binaries
    if "libQt5" not in b[0] and "cv2/qt" not in b[0].replace("\\", "/")
]
a.datas = [
    d for d in a.datas
    if "cv2/qt" not in d[0].replace("\\", "/")
]

pyz = PYZ(a.pure)

exe_icon = None
if sys.platform == "win32" and icon_ico.exists():
    exe_icon = str(icon_ico)
elif icon_png.exists():
    exe_icon = str(icon_png)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ProCullAI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=not windowed_mode,
    icon=exe_icon,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ProCullAI",
)

# On macOS, also create a native ProCullAI.app bundle
if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="ProCullAI.app",
        icon=str(icon_png) if icon_png.exists() else None,
        bundle_identifier="com.procull.ai",
        info_plist={
            "CFBundleDisplayName": "ProCull AI",
            "CFBundleShortVersionString": "1.0.0",
            "NSHighResolutionCapable": True,
        },
    )
