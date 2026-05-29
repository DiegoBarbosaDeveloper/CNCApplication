from __future__ import annotations

import customtkinter as ctk

from gui.main_window import PointRegressionWindow


def main() -> None:
    ctk.set_appearance_mode("System")
    ctk.set_default_color_theme("blue")
    app = PointRegressionWindow()
    app.mainloop()
