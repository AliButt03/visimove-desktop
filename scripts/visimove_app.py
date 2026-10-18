"""VisiMove control window: start/pause/stop tracking, calibrate, and user settings.

Tracking and calibration run as child processes (camera and OpenCV windows stay isolated from
Tk). The window talks to tracking through a one-word control file, so stopping is always a clean
camera release, never a kill. ``visimove_app.py track|calibrate ...`` runs the scripts directly;
the packaged exe re-launches itself that way.
"""

from __future__ import annotations

import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import messagebox, ttk

import yaml

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS.parent / "src"))

from visimove.config import PROJECT_ROOT  # noqa: E402  (the writable app root when packaged)

PROFILE = PROJECT_ROOT / "data" / "calibration" / "user_profile_landmark.json"
USER_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "VisiMove"
USER_CONFIG = USER_DIR / "user.yaml"
CONTROL_FILE = USER_DIR / "control.txt"
LOG_FILE = USER_DIR / "last_run.log"  # full output of the latest Start/Calibrate, for diagnosis
BACKEND_ARGS = ["--gaze-backend", "landmark", "--detector-backend", "mediapipe"]
BLINK_WARNING = (
    "Blink clicking is experimental.\n\n"
    "With it on, dwelling on a spot opens the zoom view and closing your eyes for 1.5 seconds "
    "clicks inside it. Webcam blink detection can mistake natural or long blinks for clicks, "
    "which can open, close or delete the wrong thing and lose unsaved data.\n\n"
    "Dwell clicking stays the safe default. Turn blink clicking on anyway?"
)
# Console lines worth showing as status; everything else stays in the log.
STATUS_PREFIXES = ("Cursor ", "Click:", "Zoom", "Position:", "Tracking stopped", "VisiMove error",
                   "Calibration (", "Calibration quality is", "  quality:", "  check points:", "  warning:")


def load_user_settings() -> dict:
    try:
        return yaml.safe_load(USER_CONFIG.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}


def save_user_settings(dwell_ms: int, blink_click: bool) -> None:
    USER_DIR.mkdir(parents=True, exist_ok=True)
    settings = {"cursor": {"dwell_time_ms": dwell_ms}, "blink": {"click_enabled": blink_click}}
    USER_CONFIG.write_text(yaml.safe_dump(settings), encoding="utf-8")


def child_command(mode: str, args: list[str]) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, mode, *args]
    script = SCRIPTS / ("run_tracking.py" if mode == "track" else "run_calibration.py")
    return [sys.executable, "-u", str(script), *args]


class ControlWindow:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.process: subprocess.Popen[str] | None = None
        self.mode = "idle"
        self.lines: queue.Queue[str] = queue.Queue()
        settings = load_user_settings()
        self.dwell_ms = tk.IntVar(value=int(settings.get("cursor", {}).get("dwell_time_ms", 1200)))
        self.blink_click = tk.BooleanVar(value=bool(settings.get("blink", {}).get("click_enabled", False)))
        self.status = tk.StringVar(value="Idle")
        self.position = tk.StringVar(value="")
        self.detail = tk.StringVar(
            value="Tracking starts paused: press Pause / Resume to take control."
            if PROFILE.exists()
            else "First run: press Calibrate and follow the moving dot, then Start."
        )

        root.title("VisiMove")
        root.resizable(False, False)
        frame = ttk.Frame(root, padding=16)
        frame.grid()
        ttk.Label(frame, textvariable=self.status, font=("Segoe UI", 16, "bold")).grid(row=0, columnspan=3, sticky="w")
        ttk.Label(frame, textvariable=self.position, font=("Segoe UI", 11, "bold")).grid(row=1, columnspan=3, sticky="w")
        ttk.Label(frame, textvariable=self.detail, wraplength=380).grid(row=2, columnspan=3, sticky="w", pady=(4, 12))

        self.start_button = ttk.Button(frame, text="Start", command=self.start_tracking)
        self.pause_button = ttk.Button(frame, text="Pause / Resume", command=lambda: self.send("pause_toggle"))
        self.stop_button = ttk.Button(frame, text="Stop", command=self.stop)
        self.start_button.grid(row=3, column=0, sticky="ew", padx=2)
        self.pause_button.grid(row=3, column=1, sticky="ew", padx=2)
        self.stop_button.grid(row=3, column=2, sticky="ew", padx=2)
        self.calibrate_button = ttk.Button(frame, text="Calibrate (30 s)", command=self.calibrate)
        self.calibrate_button.grid(row=4, column=0, columnspan=3, sticky="ew", padx=2, pady=(6, 12))

        ttk.Label(frame, text="Dwell time (ms)").grid(row=5, column=0, sticky="w")
        dwell = ttk.Spinbox(frame, from_=600, to=3000, increment=100, textvariable=self.dwell_ms, width=8,
                            command=self.save)
        dwell.grid(row=5, column=1, sticky="w")
        dwell.bind("<FocusOut>", lambda _e: self.save())
        ttk.Checkbutton(frame, text="Blink clicking (experimental)", variable=self.blink_click,
                        command=self.toggle_blink).grid(row=6, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Label(frame, text="Settings apply the next time you press Start.", foreground="#666").grid(
            row=7, column=0, columnspan=3, sticky="w", pady=(8, 0))

        root.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh_buttons()
        root.after(100, self.poll)

    def toggle_blink(self) -> None:
        if self.blink_click.get() and not messagebox.askyesno("Blink clicking", BLINK_WARNING, icon="warning"):
            self.blink_click.set(False)
        self.save()

    def save(self) -> None:
        try:
            dwell = min(max(int(self.dwell_ms.get()), 600), 3000)
        except (tk.TclError, ValueError):
            dwell = 1200
        self.dwell_ms.set(dwell)
        save_user_settings(dwell, self.blink_click.get())

    def start_tracking(self) -> None:
        if not PROFILE.exists():
            messagebox.showinfo("VisiMove", "No calibration yet. Press Calibrate first.")
            return
        debug = ["--show-debug"] if os.environ.get("VISIMOVE_DEBUG") else []
        self.launch("track", [*BACKEND_ARGS, "--enable-cursor", *debug], "Tracking (paused)")

    def calibrate(self) -> None:
        self.launch("calibrate", BACKEND_ARGS, "Calibrating")

    def launch(self, mode: str, args: list[str], status: str) -> None:
        if self.process is not None:
            return
        self.save()  # also creates USER_DIR
        CONTROL_FILE.unlink(missing_ok=True)
        env = {**os.environ, "VISIMOVE_USER_CONFIG": str(USER_CONFIG), "VISIMOVE_CONTROL_FILE": str(CONTROL_FILE),
               "PYTHONUNBUFFERED": "1"}
        self.process = subprocess.Popen(
            child_command(mode, args), cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.mode = mode
        self.status.set(status)
        self.detail.set("Starting camera…")
        threading.Thread(target=self.read_output, args=(self.process,), daemon=True).start()
        self.refresh_buttons()

    def read_output(self, process: subprocess.Popen[str]) -> None:
        assert process.stdout is not None
        with LOG_FILE.open("w", encoding="utf-8") as log:
            for line in process.stdout:
                log.write(line)
                log.flush()
                self.lines.put(line.rstrip())

    def send(self, command: str) -> None:
        if self.process is not None and self.mode == "track":
            USER_DIR.mkdir(parents=True, exist_ok=True)
            CONTROL_FILE.write_text(command, encoding="utf-8")

    def stop(self) -> None:
        # Calibration has its own Esc/close; only tracking listens to the control file.
        self.send("stop")

    def poll(self) -> None:
        while not self.lines.empty():
            line = self.lines.get()
            if line.startswith("Cursor paused"):
                self.status.set("Tracking (paused)")
            elif line.startswith("Cursor resumed"):
                self.status.set("Tracking (active)")
            if line.startswith("Position:"):
                self.position.set(line + ("" if line.endswith("good") else " (for best accuracy)"))
            elif line.startswith(STATUS_PREFIXES):
                self.detail.set(line.strip())
        if self.process is not None and self.process.poll() is not None:
            self.status.set("Idle" if self.process.returncode == 0 else "Stopped with an error")
            self.process = None
            self.mode = "idle"
            self.position.set("")
            self.refresh_buttons()
        self.root.after(100, self.poll)

    def refresh_buttons(self) -> None:
        running = self.process is not None
        tracking = running and self.mode == "track"
        self.start_button.state(["disabled"] if running else ["!disabled"])
        self.calibrate_button.state(["disabled"] if running else ["!disabled"])
        self.pause_button.state(["!disabled"] if tracking else ["disabled"])
        self.stop_button.state(["!disabled"] if tracking else ["disabled"])

    def close(self) -> None:
        if self.process is not None:
            if self.mode == "track":
                self.send("stop")
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            else:
                messagebox.showinfo("VisiMove", "Finish or press Esc in the calibration window first.")
                return
        self.root.destroy()


def seed_app_root() -> None:
    """Packaged only: copy bundled config (refreshed on every start, so upgrades apply) and models."""
    if not getattr(sys, "frozen", False):
        return
    bundle = Path(getattr(sys, "_MEIPASS"))
    shutil.copytree(bundle / "config", PROJECT_ROOT / "config", dirs_exist_ok=True)
    for source in (bundle / "models").rglob("*"):
        target = PROJECT_ROOT / source.relative_to(bundle)
        if source.is_file() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    (PROJECT_ROOT / "data" / "calibration").mkdir(parents=True, exist_ok=True)


def selftest() -> None:
    """Build check (``VisiMove.exe selftest``): the packaged detector and model load."""
    import numpy as np

    from visimove.config import load_config
    from visimove.pipeline.realtime_pipeline import build_detector

    config = load_config("config/default.yaml", "config/performance.yaml")
    detector = build_detector({**config.get("detection", {}), "detector_backend": "mediapipe"})
    detector.detect(np.zeros((480, 640, 3), np.uint8), 0.0)
    print(f"selftest ok: {type(detector).__name__}, app root {PROJECT_ROOT}")


def main() -> None:
    seed_app_root()
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        os.chdir(PROJECT_ROOT)
        selftest()
        return
    if len(sys.argv) > 1 and sys.argv[1] in {"track", "calibrate"}:
        os.chdir(PROJECT_ROOT)
        mode = sys.argv.pop(1)
        sys.path.insert(0, str(SCRIPTS))
        if mode == "track":
            import run_tracking

            run_tracking.main()
        else:
            import run_calibration

            run_calibration.main()
        return
    root = tk.Tk()
    ControlWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
