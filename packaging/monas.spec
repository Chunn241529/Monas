# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec cho monas — onedir console bundle (chạy: uv run pyinstaller packaging/monas.spec)."""
import os

from PyInstaller.utils.hooks import collect_all

root = os.path.abspath(os.path.join(SPECPATH, ".."))

binaries, datas, hiddenimports = [], [], []
# native lib/data mà analysis không tự thấy (import động trong hàm + DLL/data ngoài zip)
for pkg in ("ctranslate2", "faster_whisper", "onnxruntime", "piper", "sounddevice", "av", "pystray", "PIL"):
    b, d, h = collect_all(pkg)
    binaries += b
    datas += d
    hiddenimports += h

# icon cho tray + exe (tray đọc assets/monas.png trong bundle)
datas += [
    (os.path.join(root, "assets", "monas.png"), "assets"),
    (os.path.join(root, "assets", "monas.ico"), "assets"),
    (os.path.join(root, "omni", "pricing.json"), "omni"),  # bảng giá + id model cloud
]

a = Analysis(
    [os.path.join(root, "packaging", "monas_entry.py")],
    pathex=[root],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "torch", "tensorflow", "IPython", "jupyter"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="mn",
    icon=os.path.join(root, "assets", "monas.ico"),
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="mn",
)
