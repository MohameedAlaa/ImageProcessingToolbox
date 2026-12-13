# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for PixelLab | Image Processing Toolbox (--windowed --onedir)."""

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

block_cipher = None

hiddenimports = (
    [
        "PySide6.QtSvg",
        "PySide6.QtXml",
        "matplotlib.backends.backend_qtagg",
        "matplotlib.backends.backend_agg",
        "cv2",
        "numpy",
    ]
    + collect_submodules("core")
    + collect_submodules("operations")
    + collect_submodules("editor")
    + collect_submodules("anpr")
    + collect_submodules("ui")
    + ["onnxruntime", "onnxruntime.capi._pybind_state"]
)

binaries = collect_dynamic_libs("onnxruntime")

datas = [
    ("assets/branding/pixellab_logo.png", "assets/branding"),
    ("assets/branding/pixellab_icon.png", "assets/branding"),
    ("assets/branding/pixellab_icon.ico", "assets/branding"),
    ("assets/models/anpr", "assets/models/anpr"),
] + collect_data_files("matplotlib")

a = Analysis(
    ["main.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "pytest",
        "PyQt5",
        "PyQt6",
        "IPython",
        "torch",
        "torchvision",
        "torchaudio",
        "tensorflow",
        "keras",
        "tensorboard",
        "scipy",
        "pandas",
        "sklearn",
        "scikit-learn",
        "numba",
        "llvmlite",
        "pyarrow",
        "sqlalchemy",
        "openpyxl",
        "transformers",
        "fsspec",
        "jinja2",
        "cryptography",
        "bcrypt",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.Qt3DCore",
        "PySide6.QtQuick",
        "PySide6.QtQml",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="PixelLab",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon="assets/branding/pixellab_icon.ico",
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="PixelLab",
)
