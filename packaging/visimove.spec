# PyInstaller build: one folder, windowed VisiMove.exe (control window; re-launches itself for
# "track" / "calibrate"). Build: .venv\Scripts\python.exe -m PyInstaller packaging\visimove.spec
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

ROOT = Path(SPECPATH).parent
mp_datas, mp_binaries, mp_hidden = collect_all("mediapipe")

a = Analysis(
    [str(ROOT / "scripts" / "visimove_app.py")],
    pathex=[str(ROOT / "src"), str(ROOT / "scripts")],
    binaries=mp_binaries,
    datas=[
        (str(ROOT / "config"), "config"),
        (str(ROOT / "models" / "detection" / "face_landmarker.task"), "models/detection"),
        *mp_datas,
    ],
    hiddenimports=["run_tracking", "run_calibration", *mp_hidden],
    # Only the landmark backend ships; the ONNX/sklearn research backends stay out of the installer.
    # matplotlib stays: mediapipe.tasks vision imports it.
    excludes=["onnxruntime", "sklearn", "scipy", "torch", "tensorflow", "pytest", "IPython"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="VisiMove",
    console=False,
    icon=None,
)
coll = COLLECT(exe, a.binaries, a.datas, name="VisiMove")
