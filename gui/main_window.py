from __future__ import annotations

from pathlib import Path
from typing import Optional
import math

import customtkinter as ctk
from tkinter import filedialog
from PIL import Image
import cv2

from logic.image_processing import DetectedPoint, build_overlay, detect_points, load_image
from logic.regression import RegressionResult, fit_regression
from logic.serial_converter import send_gcode_to_arduino
from logic.svg_gcode import build_regression_svg, convert_svg_file_to_gcode, save_svg


class PlotCanvas(ctk.CTkCanvas):
    def __init__(self, master=None, **kwargs):
        # Use underlying tkinter Canvas via ctk wrapper
        super().__init__(master=master, **kwargs)
        self._detected_points: list[DetectedPoint] = []
        self._regression_result: Optional[RegressionResult] = None

    def set_data(self, points: list[DetectedPoint], result: Optional[RegressionResult]) -> None:
        self._detected_points = points
        self._regression_result = result
        self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        width = int(self.winfo_width() or self['width'])
        height = int(self.winfo_height() or self['height'])
        margin_left = 66
        margin_right = 28
        margin_top = 24
        margin_bottom = 54

        # background
        self.create_rectangle(0, 0, width, height, fill="#FAFEFF", outline="")

        if not self._regression_result or not self._detected_points:
            self.create_text(width // 2, height // 2, text="Carga una imagen para ver la regresión", fill="#6E758C", font=("Sans", 12))
            return

        grid_max = 8.0

        x_min = 0.0
        y_min = 0.0
        x_max = grid_max
        y_max = grid_max

        plot_width = max(1.0, width - margin_left - margin_right)
        plot_height = max(1.0, height - margin_top - margin_bottom)

        def map_x(v: float) -> float:
            return margin_left + ((v - x_min) / (x_max - x_min)) * plot_width

        def map_y(v: float) -> float:
            return margin_top + ((y_max - v) / (y_max - y_min)) * plot_height

        # grid
        grid_steps = int(grid_max)
        for i in range(grid_steps + 1):
            x = margin_left + i * plot_width / grid_steps
            self.create_line(x, margin_top, x, margin_top + plot_height, fill="#E0E6EE")
        for i in range(grid_steps + 1):
            y = margin_top + i * plot_height / grid_steps
            self.create_line(margin_left, y, margin_left + plot_width, y, fill="#E0E6EE")

        # bounding box
        self.create_rectangle(margin_left, margin_top, margin_left + plot_width, margin_top + plot_height, outline="#2E374D", width=2)

        # points
        for p in self._detected_points:
            px = map_x(p.x)
            py = map_y(p.y)
            r = 4.5
            self.create_oval(px - r, py - r, px + r, py + r, fill="#2B82EE", outline="")

        # regression line
        coords = []
        for xval, yval in zip(self._regression_result.x_fit, self._regression_result.y_fit):
            coords.extend((map_x(xval), map_y(yval)))
        if coords:
            self.create_line(*coords, fill="#D93A2E", width=2.5)

        # ticks
        tick_labels = int(grid_max)
        for i in range(tick_labels + 1):
            xv = x_min + (x_max - x_min) * i / tick_labels
            yv = y_min + (y_max - y_min) * i / tick_labels
            x = margin_left + plot_width * i / tick_labels
            self.create_text(
                x - 14,
                margin_top + plot_height + 20,
                text=f"{xv:.1f}",
                anchor="nw",
                fill="#2E374D",
                font=("Sans", 9),
            )
            y = margin_top + plot_height - plot_height * i / tick_labels
            self.create_text(
                8,
                y + 4,
                text=f"{yv:.1f}",
                anchor="nw",
                fill="#2E374D",
                font=("Sans", 9),
            )


class PointRegressionWindow(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Detector de puntos y regresión")
        self.geometry("960x640")
        self.configure(fg_color="#E9EEF5")

        self._font_title = ctk.CTkFont(family="Segoe UI", size=17, weight="bold")
        self._font_label = ctk.CTkFont(family="Segoe UI", size=12, weight="normal")
        self._font_button = ctk.CTkFont(family="Segoe UI", size=12, weight="bold")

        self._original_image = None
        self._overlay_image = None
        self._detected_points: list[DetectedPoint] = []
        self._grid_points: list[DetectedPoint] = []
        self._regression_result: Optional[RegressionResult] = None
        self._preview_image: Optional[ctk.CTkImage] = None

        # layout: left sidebar, right main
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        sidebar = ctk.CTkFrame(
            self,
            corner_radius=18,
            fg_color="#F8FAFD",
            border_width=1,
            border_color="#D9E1EB",
        )
        sidebar.grid(row=0, column=0, sticky="nswe", padx=12, pady=12)
        sidebar.grid_rowconfigure(18, weight=1)
        sidebar.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            sidebar,
            text="Controles",
            font=self._font_title,
            text_color="#24324A",
        ).grid(row=0, column=0, padx=12, pady=(12, 10), sticky="w")

        open_button = ctk.CTkButton(
            sidebar,
            text="Abrir imagen",
            command=self._on_open_image_clicked,
            corner_radius=12,
            height=38,
            font=self._font_button,
            fg_color="#0D6EFD",
            hover_color="#0B5ED7",
            text_color="#FFFFFF",
        )
        open_button.grid(row=1, column=0, pady=(0, 8), padx=12, sticky="we")

        capture_button = ctk.CTkButton(
            sidebar,
            text="Tomar foto",
            command=self._on_capture_image_clicked,
            corner_radius=12,
            height=38,
            font=self._font_button,
            fg_color="#0D6EFD",
            hover_color="#0B5ED7",
            text_color="#FFFFFF",
        )
        capture_button.grid(row=2, column=0, pady=(0, 8), padx=12, sticky="we")

        refresh_button = ctk.CTkButton(
            sidebar,
            text="Detectar y ajustar",
            command=self._on_refresh_clicked,
            corner_radius=12,
            height=38,
            font=self._font_button,
            fg_color="#198754",
            hover_color="#157347",
            text_color="#FFFFFF",
        )
        refresh_button.grid(row=3, column=0, pady=(0, 14), padx=12, sticky="we")

        export_svg_button = ctk.CTkButton(
            sidebar,
            text="Exportar SVG",
            command=self._on_export_svg_clicked,
            corner_radius=12,
            height=36,
            font=self._font_button,
            fg_color="#6C757D",
            hover_color="#5C636A",
            text_color="#FFFFFF",
        )
        export_svg_button.grid(row=4, column=0, pady=(0, 8), padx=12, sticky="we")

        send_button = ctk.CTkButton(
            sidebar,
            text="SVG a G-code y enviar",
            command=self._on_send_gcode_clicked,
            corner_radius=12,
            height=36,
            font=self._font_button,
            fg_color="#C0392B",
            hover_color="#A93226",
            text_color="#FFFFFF",
        )
        send_button.grid(row=5, column=0, pady=(0, 14), padx=12, sticky="we")

        self.model_dropdown = ctk.CTkComboBox(
            sidebar,
            values=["Lineal", "Logarítmica", "ln", "Polinómica"],
            command=lambda v: self._on_parameter_changed(),
            corner_radius=10,
            height=36,
            font=self._font_label,
            dropdown_font=self._font_label,
            fg_color="#FFFFFF",
            border_color="#C8D3E1",
            button_color="#E9EEF5",
            button_hover_color="#DDE5F0",
            text_color="#24324A",
        )
        self.model_dropdown.set("Lineal")
        self.model_dropdown.grid(row=6, column=0, padx=12, sticky="we")

        self.model_hint_label = ctk.CTkLabel(
            sidebar,
            text="Tipo de regresión: Lineal",
            font=self._font_label,
            text_color="#5B677D",
        )
        self.model_hint_label.grid(row=7, column=0, padx=12, pady=(6, 10), sticky="w")

        ctk.CTkLabel(sidebar, text="Puerto Arduino", font=self._font_label, text_color="#24324A").grid(row=8, column=0, padx=12, sticky="w")
        self.port_entry = ctk.CTkEntry(
            sidebar,
            corner_radius=10,
            height=34,
            font=self._font_label,
            fg_color="#FFFFFF",
            border_color="#C8D3E1",
            text_color="#24324A",
        )
        self.port_entry.insert(0, "/dev/ttyUSB0")
        self.port_entry.grid(row=9, column=0, padx=12, pady=(4, 8), sticky="we")

        ctk.CTkLabel(sidebar, text="Baudrate", font=self._font_label, text_color="#24324A").grid(row=10, column=0, padx=12, sticky="w")
        self.baud_entry = ctk.CTkEntry(
            sidebar,
            corner_radius=10,
            height=34,
            font=self._font_label,
            fg_color="#FFFFFF",
            border_color="#C8D3E1",
            text_color="#24324A",
        )
        self.baud_entry.insert(0, "115200")
        self.baud_entry.grid(row=11, column=0, padx=12, pady=(4, 10), sticky="we")

        ctk.CTkLabel(sidebar, text="Grado", font=self._font_label, text_color="#24324A").grid(row=12, column=0, padx=12, sticky="w")
        self.degree_spin = ctk.CTkEntry(
            sidebar,
            corner_radius=10,
            height=34,
            font=self._font_label,
            fg_color="#FFFFFF",
            border_color="#C8D3E1",
            text_color="#24324A",
        )
        self.degree_spin.insert(0, "2")
        self.degree_spin.grid(row=13, column=0, padx=12, pady=(4, 10), sticky="we")

        ctk.CTkLabel(sidebar, text="Área mínima", font=self._font_label, text_color="#24324A").grid(row=14, column=0, padx=12, sticky="w")
        self.min_area_spin = ctk.CTkEntry(
            sidebar,
            corner_radius=10,
            height=34,
            font=self._font_label,
            fg_color="#FFFFFF",
            border_color="#C8D3E1",
            text_color="#24324A",
        )
        self.min_area_spin.insert(0, "25")
        self.min_area_spin.grid(row=15, column=0, padx=12, pady=(4, 10), sticky="we")

        self.status_label = ctk.CTkLabel(
            sidebar,
            text="Carga una imagen para comenzar.",
            corner_radius=10,
            fg_color="#EDF2FA",
            text_color="#405170",
            font=self._font_label,
            anchor="w",
            justify="left",
            padx=10,
        )
        self.status_label.grid(row=16, column=0, padx=12, pady=(10, 8), sticky="we")

        ctk.CTkLabel(sidebar, text="Puntos detectados", font=self._font_label, text_color="#24324A").grid(row=17, column=0, padx=12, sticky="w")
        self.points_view = ctk.CTkTextbox(
            sidebar,
            width=260,
            height=200,
            corner_radius=12,
            fg_color="#FFFFFF",
            border_width=1,
            border_color="#D7DFEA",
            font=ctk.CTkFont(family="Consolas", size=11),
            text_color="#2F3C54",
        )
        self.points_view.grid(row=18, column=0, padx=12, pady=(6, 12), sticky="nswe")
        self.points_view.configure(state="disabled")

        # main area
        main_frame = ctk.CTkFrame(
            self,
            corner_radius=18,
            fg_color="#F8FAFD",
            border_width=1,
            border_color="#D9E1EB",
        )
        main_frame.grid(row=0, column=1, sticky="nswe", padx=12, pady=12)
        main_frame.grid_rowconfigure(3, weight=1)
        main_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            main_frame,
            text="Vista previa",
            font=self._font_title,
            text_color="#24324A",
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(12, 8))

        preview_card = ctk.CTkFrame(
            main_frame,
            corner_radius=14,
            fg_color="#FFFFFF",
            border_width=1,
            border_color="#D7DFEA",
        )
        preview_card.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 12))
        preview_card.grid_columnconfigure(0, weight=1)
        preview_card.grid_rowconfigure(0, weight=1)

        self.preview_label = ctk.CTkLabel(preview_card, text="", width=640, height=260)
        self.preview_label.grid(row=0, column=0, sticky="nsew", padx=12, pady=12)

        # regression summary
        summary_card = ctk.CTkFrame(
            main_frame,
            corner_radius=14,
            fg_color="#FFFFFF",
            border_width=1,
            border_color="#D7DFEA",
        )
        summary_card.grid(row=2, column=0, sticky="we", padx=14, pady=(0, 10))
        summary_card.grid_columnconfigure((0, 1, 2), weight=1)

        self.equation_label = ctk.CTkLabel(summary_card, text="Ecuación: -", font=self._font_label, text_color="#2F3C54", anchor="w")
        self.equation_label.grid(row=0, column=0, sticky="w", padx=12, pady=10)
        self.r2_label = ctk.CTkLabel(summary_card, text="R²: -", font=self._font_label, text_color="#2F3C54")
        self.r2_label.grid(row=0, column=1, padx=8, pady=10)
        self.points_count_label = ctk.CTkLabel(summary_card, text="Puntos: 0", font=self._font_label, text_color="#2F3C54", anchor="e")
        self.points_count_label.grid(row=0, column=2, sticky="e", padx=12, pady=10)

        plot_card = ctk.CTkFrame(
            main_frame,
            corner_radius=14,
            fg_color="#FFFFFF",
            border_width=1,
            border_color="#D7DFEA",
        )
        plot_card.grid(row=3, column=0, sticky="nsew", padx=14, pady=(0, 14))
        plot_card.grid_columnconfigure(0, weight=1)
        plot_card.grid_rowconfigure(0, weight=1)

        self.plot_canvas = PlotCanvas(plot_card, width=640, height=320, highlightthickness=0, bg="#FFFFFF")
        self.plot_canvas.grid(row=0, column=0, sticky="nsew", padx=12, pady=12)

    def _on_open_image_clicked(self) -> None:
        path = filedialog.askopenfilename(title="Selecciona una imagen", filetypes=[("Imágenes", "*.png *.jpg *.jpeg *.webp *.bmp *.tiff")])
        if not path:
            return
        self._load_image_from_path(path)

    def _on_capture_image_clicked(self) -> None:
        try:
            image = self._capture_from_camera()
        except Exception as exc:
            self._set_status(f"No se pudo capturar la imagen: {exc}")
            return
        if image is None:
            self._set_status("Captura cancelada.")
            return
        self._original_image = image
        self._set_status("Imagen capturada desde la camara.")
        self._process_current_image()

    def _on_refresh_clicked(self) -> None:
        if self._original_image is None:
            self._set_status("Primero carga una imagen.")
            return
        self._process_current_image()

    def _on_export_svg_clicked(self) -> None:
        if self._original_image is None or self._regression_result is None:
            self._set_status("No hay regresión ajustada para exportar a SVG.")
            return

        svg_content = build_regression_svg(self._regression_result, width_cm=4.0, height_cm=4.0)
        suggested_path = self._default_output_dir() / "regresion.svg"
        target = filedialog.asksaveasfilename(
            title="Guardar SVG",
            defaultextension=".svg",
            initialfile=suggested_path.name,
            initialdir=str(suggested_path.parent),
            filetypes=[("SVG", "*.svg")],
        )
        if not target:
            return

        output_path = save_svg(svg_content, target)
        self._set_status(f"SVG generado: {output_path.name}")

    def _on_send_gcode_clicked(self) -> None:
        if self._original_image is None or self._regression_result is None:
            self._set_status("No hay regresión ajustada para convertir y enviar.")
            return

        port = (self.port_entry.get() or "").strip() if hasattr(self.port_entry, "get") else ""
        if not port:
            port = "/dev/ttyUSB0"

        try:
            baud_rate = int(self.baud_entry.get()) if hasattr(self.baud_entry, "get") else 115200
        except Exception:
            baud_rate = 115200

        output_dir = self._default_output_dir()
        svg_path = output_dir / "regresion.svg"
        gcode_path = output_dir / "regresion.gcode"

        try:
            svg_content = build_regression_svg(self._regression_result, width_cm=4.0, height_cm=4.0)
            save_svg(svg_content, svg_path)
            convert_svg_file_to_gcode(
                svg_path,
                gcode_path,
                max_x=40.0,
                max_y=40.0,
                scale_x=1.0,
                scale_y=1.0,
            )

            gcode_lines = gcode_path.read_text(encoding="utf-8").splitlines()
            responses = send_gcode_to_arduino(gcode_lines, port=port, baud_rate=baud_rate)
            if responses:
                self._set_status(
                    f"Enviado a Arduino. SVG: {svg_path.name}, G-code: {gcode_path.name}, respuestas: {len(responses)}"
                )
            else:
                self._set_status(f"Enviado a Arduino sin respuestas. G-code: {gcode_path.name}")
        except Exception as exc:
            self._set_status(f"Error al enviar G-code: {exc}")

    def _on_parameter_changed(self) -> None:
        self.model_hint_label.configure(text=f"Tipo de regresión: {self._selected_model()}")
        if self._original_image is not None:
            self._process_current_image()

    def _load_image_from_path(self, path: str) -> None:
        try:
            self._original_image = load_image(path)
        except Exception as exc:
            self._set_status(f"No se pudo abrir la imagen: {exc}")
            return

        self._set_status(f"Imagen cargada: {Path(path).name}")
        self._process_current_image()

    def _process_current_image(self) -> None:
        if self._original_image is None:
            return

        try:
            min_area = int(self.min_area_spin.get()) if hasattr(self.min_area_spin, 'get') else int(self.min_area_spin.get())
        except Exception:
            min_area = 25

        try:
            self._detected_points = detect_points(self._original_image, min_area=min_area)
            self._grid_points = self._scale_points_to_grid(self._detected_points, grid_max=8.0)
            self._overlay_image = build_overlay(self._original_image, self._detected_points)
            preview_image = self._image_to_ctk_image(self._overlay_image)
            self._preview_image = preview_image
            self.preview_label.configure(image=preview_image, text="")
            self._fill_points_view()
            self.points_count_label.configure(text=f"Puntos: {len(self._detected_points)}")

            if len(self._grid_points) < 2:
                self._regression_result = None
                self.equation_label.configure(text="Ecuación: se necesitan al menos 2 puntos")
                self.r2_label.configure(text="R²: -")
                self._set_status("Se detectaron menos de 2 puntos, no se puede ajustar una regresión.")
                self.plot_canvas.set_data(self._grid_points, None)
                return

            model = self._selected_model()
            try:
                degree = int(self.degree_spin.get())
            except Exception:
                degree = int(self.degree_spin.get()) if hasattr(self.degree_spin, 'get') else 2

            self._regression_result = fit_regression([(p.x, p.y) for p in self._grid_points], model, degree)
            equation_text = self._regression_result.equation
            if model == "Lineal":
                x_values = [p.x for p in self._grid_points]
                y_values = [p.y for p in self._grid_points]
                count = len(x_values)
                sum_x = math.fsum(x_values)
                sum_y = math.fsum(y_values)
                sum_xx = math.fsum(value * value for value in x_values)
                sum_xy = math.fsum(x * y for x, y in zip(x_values, y_values))
                denominator = count * sum_xx - sum_x * sum_x
                if abs(denominator) > 1e-12:
                    slope = (count * sum_xy - sum_x * sum_y) / denominator
                    intercept = (sum_y - slope * sum_x) / count
                    equation_text = f"y = {slope:.4f}x + {intercept:.4f} (rejilla 0-8)"

            self.equation_label.configure(text=f"Ecuación: {equation_text}")
            self.r2_label.configure(text=f"R²: {self._regression_result.r_squared:.4f}")
            self._set_status(f"{len(self._detected_points)} puntos detectados y regresión ajustada.")
            self.plot_canvas.set_data(self._grid_points, self._regression_result)
        except Exception as exc:
            self._regression_result = None
            self._set_status(str(exc))
            self.equation_label.configure(text="Ecuación: -")
            self.r2_label.configure(text="R²: -")
            self.plot_canvas.set_data(self._grid_points, None)

    def _selected_model(self) -> str:
        return self.model_dropdown.get()

    def _fill_points_view(self) -> None:
        lines = []
        points = self._grid_points if self._grid_points else self._detected_points
        for index, point in enumerate(points, start=1):
            lines.append(f"{index:02d}  x={point.x:.2f}  y={point.y:.2f}  area={point.area}")
        if not lines:
            lines = ["No se detectaron puntos."]
        self.points_view.configure(state="normal")
        self.points_view.delete("0.0", "end")
        self.points_view.insert("0.0", "\n".join(lines))
        self.points_view.configure(state="disabled")

    def _set_status(self, message: str) -> None:
        self.status_label.configure(text=message)

    def _capture_from_camera(self) -> Image.Image | None:
        capture = cv2.VideoCapture(0)
        if not capture.isOpened():
            raise ValueError("No se pudo abrir la camara.")

        window_name = "Camara - Espacio para capturar, ESC para salir"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        captured_frame = None

        while True:
            ret, frame = capture.read()
            if not ret:
                capture.release()
                cv2.destroyAllWindows()
                raise ValueError("No se pudo leer la camara.")

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key in (32, ord("c")):
                captured_frame = frame
                break

        capture.release()
        cv2.destroyAllWindows()

        if captured_frame is None:
            return None

        rgb_frame = cv2.cvtColor(captured_frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb_frame)

    def _default_output_dir(self) -> Path:
        return Path(__file__).resolve().parents[1] / "output"

    def _scale_points_to_grid(self, points: list[DetectedPoint], grid_max: float) -> list[DetectedPoint]:
        if not points:
            return []
        x_values = [p.x for p in points]
        y_values = [p.y for p in points]
        x_min = min(x_values)
        y_min = min(y_values)
        x_span = max(max(x_values) - x_min, 1e-9)
        y_span = max(max(y_values) - y_min, 1e-9)
        scaled: list[DetectedPoint] = []
        for point in points:
            x_grid = ((point.x - x_min) / x_span) * grid_max
            y_grid = ((point.y - y_min) / y_span) * grid_max
            scaled.append(DetectedPoint(float(x_grid), float(y_grid), point.area))
        return scaled

    def _image_to_ctk_image(self, image: Image.Image) -> ctk.CTkImage:
        preview = image.copy()
        preview.thumbnail(self._preview_max_size(), Image.Resampling.LANCZOS)
        return ctk.CTkImage(light_image=preview, dark_image=preview, size=preview.size)

    def _preview_max_size(self) -> tuple[int, int]:
        width = int(self.preview_label.winfo_width() or 0)
        height = int(self.preview_label.winfo_height() or 0)
        if width <= 10:
            width = 640
        if height <= 10:
            height = 260
        return max(1, width - 24), max(1, height - 24)

