from __future__ import annotations

from typing import Any


class PauseButton:
    """Always-on-top Pause/Resume pill at the top of the screen; looking at it toggles tracking.

    Tk window driven from the tracking loop with ``render()`` (no mainloop of its own). The fill
    bar shows how long the user has looked at it, so a toggle never comes as a surprise.
    """

    def __init__(self, rect: tuple[int, int, int, int]) -> None:
        import tkinter as tk

        left, top, width, height = rect
        self.width, self.height = width, height
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.92)
        self.root.geometry(f"{width}x{height}+{left}+{top}")
        self.root.configure(bg="#070b1d")
        self.canvas = tk.Canvas(self.root, width=width, height=height, bg="#070b1d", highlightthickness=0)
        self.canvas.pack()
        self._last: tuple[bool, int] | None = None
        self._visible = True

    def render(self, paused: bool, progress: float, visible: bool = True) -> None:
        if visible != self._visible:  # hidden under a zoom view, whose click-type buttons sit here
            self._visible = visible
            self.root.deiconify() if visible else self.root.withdraw()
        state = (paused, round(progress * 40))
        if state != self._last:  # redraw only when something visible changed
            self._last = state
            self._draw(paused, progress)
        self.root.update()

    def _draw(self, paused: bool, progress: float) -> None:
        c, w, h = self.canvas, self.width, self.height
        c.delete("all")
        accent = "#34d399" if paused else "#6ee7ff"
        c.create_rectangle(2, 2, w - 2, h - 2, outline=accent, width=3)
        if progress > 0:
            c.create_rectangle(5, 5, 5 + (w - 10) * progress, h - 5, fill="#1e3a5f", width=0)
        label = "Paused - look here to resume" if paused else "Look here to pause"
        c.create_text(w // 2, h // 2, text=label, fill="white", font=("Segoe UI", -22, "bold"))

    def close(self) -> None:
        try:
            self.root.destroy()
        except Exception:  # noqa: BLE001 - already gone
            pass


def build_pause_button(rect: tuple[int, int, int, int]) -> Any:
    try:
        return PauseButton(rect)
    except Exception as exc:  # noqa: BLE001 - no display/Tk: tracking still runs, keys still work
        print(f"Pause button unavailable: {exc}")
        return None
