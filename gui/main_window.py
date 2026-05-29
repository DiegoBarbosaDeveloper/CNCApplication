from __future__ import annotations

from pathlib import Path
from typing import Optional
import math

import customtkinter as ctk
from tkinter import filedialog
from PIL import Image, ImageTk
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

        grid_cells_x = 8
        grid_cells_y = 8
        grid_max_x = 8.0
        grid_max_y = 8.0

        x_min = 0.0
        y_min = 0.0
        x_max = grid_max_x
        y_max = grid_max_y

        plot_width = max(1.0, width - margin_left - margin_right)
        plot_height = max(1.0, height - margin_top - margin_bottom)

        def map_x(v: float) -> float:
            return margin_left + ((v - x_min) / (x_max - x_min)) * plot_width

        def map_y(v: float) -> float:
            return margin_top + ((y_max - v) / (y_max - y_min)) * plot_height

        # grid
        for i in range(grid_cells_x + 1):
            x = margin_left + i * plot_width / grid_cells_x
            self.create_line(x, margin_top, x, margin_top + plot_height, fill="#E0E6EE")
        for i in range(grid_cells_y + 1):
            y = margin_top + i * plot_height / grid_cells_y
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
        for i in range(grid_cells_x + 1):
            xv = x_min + (x_max - x_min) * i / grid_cells_x
            x = margin_left + plot_width * i / grid_cells_x
            self.create_text(
                x - 14,
                margin_top + plot_height + 20,
                text=f"{xv:.1f}",
                anchor="nw",
                fill="#2E374D",
                font=("Sans", 9),
            )
        for i in range(grid_cells_y + 1):
            yv = y_min + (y_max - y_min) * i / grid_cells_y
            y = margin_top + plot_height - plot_height * i / grid_cells_y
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

        self._source_image = None
        self._original_image = None
        self._overlay_image = None
        self._detected_points: list[DetectedPoint] = []
        self._grid_points: list[DetectedPoint] = []
        self._regression_result: Optional[RegressionResult] = None
        self._preview_image: Optional[ctk.CTkImage] = None
        self._preview_photo = None
        self._preview_image_size = (0, 0)
        self._preview_scale = (1.0, 1.0)
        self._crop_start: Optional[tuple[int, int]] = None
        self._crop_rect_id: Optional[int] = None
        self._crop_bounds_image: Optional[tuple[int, int, int, int]] = None
        self._crop_applied = False
        self._selection_mode = "crop"
        self._origin_image: Optional[tuple[int, int]] = None
        self._limit_image: Optional[tuple[int, int]] = None
        self._origin_marker_id: Optional[int] = None
        self._limit_marker_id: Optional[int] = None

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

        self.preview_canvas = ctk.CTkCanvas(preview_card, width=640, height=260, highlightthickness=0, bg="#FFFFFF")
        self.preview_canvas.grid(row=0, column=0, sticky="nsew", padx=12, pady=12)
        self.preview_canvas.bind("<ButtonPress-1>", self._on_crop_start)
        self.preview_canvas.bind("<B1-Motion>", self._on_crop_drag)
        self.preview_canvas.bind("<ButtonRelease-1>", self._on_crop_end)

        crop_controls = ctk.CTkFrame(preview_card, fg_color="transparent")
        crop_controls.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 10))
        crop_controls.grid_columnconfigure((0, 1), weight=1)

        self.apply_crop_button = ctk.CTkButton(
            crop_controls,
            text="Aplicar recorte",
            command=self._on_apply_crop_clicked,
            corner_radius=10,
            height=34,
            font=self._font_button,
            fg_color="#0D6EFD",
            hover_color="#0B5ED7",
            text_color="#FFFFFF",
        )
        self.apply_crop_button.grid(row=0, column=0, padx=(0, 6), sticky="ew")

        self.reset_crop_button = ctk.CTkButton(
            crop_controls,
            text="Restablecer imagen",
            command=self._on_reset_crop_clicked,
            corner_radius=10,
            height=34,
            font=self._font_button,
            fg_color="#6C757D",
            hover_color="#5C636A",
            text_color="#FFFFFF",
        )
        self.reset_crop_button.grid(row=0, column=1, padx=(6, 0), sticky="ew")

        origin_controls = ctk.CTkFrame(preview_card, fg_color="transparent")
        origin_controls.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 10))
        origin_controls.grid_columnconfigure((0, 1), weight=1)

        self.origin_button = ctk.CTkButton(
            origin_controls,
            text="Seleccionar punto de origen",
            command=self._on_select_origin_clicked,
            corner_radius=10,
            height=34,
            font=self._font_button,
            fg_color="#0D6EFD",
            hover_color="#0B5ED7",
            text_color="#FFFFFF",
        )
        self.origin_button.grid(row=0, column=0, padx=(0, 6), sticky="ew")

        self.limit_button = ctk.CTkButton(
            origin_controls,
            text="Seleccionar punto limite",
            command=self._on_select_limit_clicked,
            corner_radius=10,
            height=34,
            font=self._font_button,
            fg_color="#6C757D",
            hover_color="#5C636A",
            text_color="#FFFFFF",
        )
        self.limit_button.grid(row=0, column=1, padx=(6, 0), sticky="ew")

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
        self._source_image = image
        self._original_image = image
        self._crop_applied = False
        self._origin_image = None
        self._clear_origin_marker()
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

        svg_content = build_regression_svg(
            self._regression_result,
            width_cm=4.0,
            height_cm=4.0,
            grid_max_x=8.0,
            grid_max_y=8.0,
        )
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
        if self._origin_image and self._limit_image:
            origin_x, origin_y = self._origin_in_detected_coords()
            limit_x, limit_y = self._point_in_detected_coords(self._limit_image)
            x_span = max(abs(limit_x - origin_x), 1e-9)
            y_span = max(abs(limit_y - origin_y), 1e-9)
            x_dir = 1.0 if limit_x >= origin_x else -1.0
            y_dir = 1.0 if limit_y >= origin_y else -1.0
        else:
            origin_x = min(x_values)
            origin_y = min(y_values)
            x_span = max(max(x_values) - origin_x, 1e-9)
            y_span = max(max(y_values) - origin_y, 1e-9)
            x_dir = 1.0
            y_dir = 1.0
        if not port:
            port = "/dev/ttyUSB0"
            if x_dir > 0:
                x_grid = ((point.x - origin_x) / x_span) * grid_max_x
            else:
                x_grid = ((origin_x - point.x) / x_span) * grid_max_x

            if y_dir > 0:
                y_grid = ((point.y - origin_y) / y_span) * grid_max_y
            else:
                y_grid = ((origin_y - point.y) / y_span) * grid_max_y
            baud_rate = int(self.baud_entry.get()) if hasattr(self.baud_entry, "get") else 115200
        except Exception:
            baud_rate = 115200

        output_dir = self._default_output_dir()
        svg_path = output_dir / "regresion.svg"
        gcode_path = output_dir / "regresion.gcode"

        try:
            svg_content = build_regression_svg(
                self._regression_result,
                width_cm=4.0,
                height_cm=4.0,
                grid_max_x=8.0,
                grid_max_y=8.0,
            )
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
            self._source_image = load_image(path)
            self._original_image = self._source_image
            self._crop_applied = False
            self._origin_image = None
            self._clear_origin_marker()
        except Exception as exc:
            self._set_status(f"No se pudo abrir la imagen: {exc}")
            return

        self._set_status(f"Imagen cargada: {Path(path).name}")
        self._process_current_image()

    def _process_current_image(self) -> None:
        if self._original_image is None:
            return

        if not self._crop_applied:
            self._update_preview_canvas(self._original_image)
            self._regression_result = None
            self.equation_label.configure(text="Ecuación: -")
            self.r2_label.configure(text="R²: -")
            self.points_count_label.configure(text="Puntos: 0")
            self.plot_canvas.set_data([], None)
            self._set_status("Recorta la imagen para continuar.")
            return

        try:
            min_area = int(self.min_area_spin.get()) if hasattr(self.min_area_spin, 'get') else int(self.min_area_spin.get())
        except Exception:
            min_area = 25

        try:
            self._detected_points = detect_points(self._original_image, min_area=min_area)
            filtered_points = self._exclude_special_points(self._detected_points)
            self._overlay_image = build_overlay(self._original_image, filtered_points)
            self._update_preview_canvas(self._overlay_image)
            self._fill_points_view()
            self.points_count_label.configure(text=f"Puntos: {len(filtered_points)}")

            if self._origin_image is None:
                self._regression_result = None
                self.equation_label.configure(text="Ecuación: selecciona el origen")
                self.r2_label.configure(text="R²: -")
                self._set_status("Selecciona el punto de origen para calcular la regresión.")
                self.plot_canvas.set_data([], None)
                return

            if self._limit_image is None:
                self._regression_result = None
                self.equation_label.configure(text="Ecuación: selecciona el punto limite")
                self.r2_label.configure(text="R²: -")
                self._set_status("Selecciona el punto limite (8,8) para calcular la regresión.")
                self.plot_canvas.set_data([], None)
                return

            self._grid_points = self._scale_points_to_grid(filtered_points, grid_max_x=8.0, grid_max_y=8.0)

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
            self._set_status(f"{len(filtered_points)} puntos detectados y regresión ajustada.")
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

    def _on_crop_start(self, event) -> None:
        if self._original_image is None:
            return
        if self._selection_mode == "origin":
            self._set_origin_from_click(event)
            return
        if self._selection_mode == "limit":
            self._set_limit_from_click(event)
            return
        x, y = self._clamp_to_preview(event.x, event.y)
        self._crop_start = (x, y)
        if self._crop_rect_id is not None:
            self.preview_canvas.delete(self._crop_rect_id)
            self._crop_rect_id = None

    def _on_crop_drag(self, event) -> None:
        if self._crop_start is None:
            return
        if self._selection_mode != "crop":
            return
        x, y = self._clamp_to_preview(event.x, event.y)
        x0, y0 = self._crop_start
        if self._crop_rect_id is None:
            self._crop_rect_id = self.preview_canvas.create_rectangle(
                x0,
                y0,
                x,
                y,
                outline="#2563EB",
                width=2,
            )
        else:
            self.preview_canvas.coords(self._crop_rect_id, x0, y0, x, y)

    def _on_crop_end(self, event) -> None:
        if self._crop_start is None:
            return
        if self._selection_mode != "crop":
            return
        x, y = self._clamp_to_preview(event.x, event.y)
        x0, y0 = self._crop_start
        if abs(x - x0) < 2 or abs(y - y0) < 2:
            self._crop_start = None
            if self._crop_rect_id is not None:
                self.preview_canvas.delete(self._crop_rect_id)
                self._crop_rect_id = None
            return
        if self._crop_rect_id is not None:
            self.preview_canvas.coords(self._crop_rect_id, x0, y0, x, y)

        left = min(x0, x)
        right = max(x0, x)
        top = min(y0, y)
        bottom = max(y0, y)
        scale_x, scale_y = self._preview_scale
        if scale_x <= 0 or scale_y <= 0:
            self._crop_bounds_image = None
            return

        crop_left = int(left / scale_x)
        crop_top = int(top / scale_y)
        crop_right = int(right / scale_x)
        crop_bottom = int(bottom / scale_y)
        self._crop_bounds_image = (crop_left, crop_top, crop_right, crop_bottom)

    def _on_apply_crop_clicked(self) -> None:
        if self._original_image is None:
            self._set_status("No hay imagen cargada.")
            return
        if self._crop_bounds_image is None:
            self._set_status("Selecciona un area para recortar.")
            return

        crop_left, crop_top, crop_right, crop_bottom = self._crop_bounds_image
        crop_left = max(0, min(crop_left, self._original_image.width - 1))
        crop_right = max(crop_left + 1, min(crop_right, self._original_image.width))
        crop_top = max(0, min(crop_top, self._original_image.height - 1))
        crop_bottom = max(crop_top + 1, min(crop_bottom, self._original_image.height))

        self._original_image = self._original_image.crop((crop_left, crop_top, crop_right, crop_bottom))
        self._crop_start = None
        self._crop_bounds_image = None
        self._origin_image = None
        self._clear_origin_marker()
        self._limit_image = None
        self._clear_limit_marker()
        self._crop_applied = True
        self._selection_mode = "origin"
        if self._crop_rect_id is not None:
            self.preview_canvas.delete(self._crop_rect_id)
            self._crop_rect_id = None
        self._set_status("Recorte aplicado. Selecciona el punto de origen.")
        self._process_current_image()

    def _on_reset_crop_clicked(self) -> None:
        if self._source_image is None:
            self._set_status("No hay imagen original para restablecer.")
            return
        self._original_image = self._source_image
        self._crop_start = None
        self._crop_bounds_image = None
                filtered_points = self._exclude_special_points(self._detected_points)
        self._origin_image = None
        self._limit_image = None
        if self._crop_rect_id is not None:
            self.preview_canvas.delete(self._crop_rect_id)
            self._crop_rect_id = None
        self._clear_origin_marker()
        self._clear_limit_marker()
        self._set_status("Imagen restablecida.")
        self._process_current_image()

    def _on_select_origin_clicked(self) -> None:
        if self._original_image is None:
            self._set_status("No hay imagen cargada.")
            return
        self._selection_mode = "origin"
        self._set_status("Haz click en la vista previa para definir el origen.")

    def _on_select_limit_clicked(self) -> None:
        if self._original_image is None:
            self._set_status("No hay imagen cargada.")
            return
        self._selection_mode = "limit"
        self._set_status("Haz click en la vista previa para definir el punto limite (8,8).")

    def _set_origin_from_click(self, event) -> None:
        x, y = self._clamp_to_preview(event.x, event.y)
        img_x, img_y = self._preview_to_image_coords(x, y)
        self._origin_image = (img_x, img_y)
        self._selection_mode = "limit"
        self._draw_origin_marker()
        self._set_status("Origen actualizado. Ahora selecciona el punto limite (8,8).")
        self._process_current_image()

    def _set_limit_from_click(self, event) -> None:
        x, y = self._clamp_to_preview(event.x, event.y)
        img_x, img_y = self._preview_to_image_coords(x, y)
        self._limit_image = (img_x, img_y)
        self._selection_mode = "crop"
        self._draw_limit_marker()
        self._set_status("Punto limite actualizado. El punto no se usa en la regresion.")
        self._process_current_image()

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

    def _scale_points_to_grid(self, points: list[DetectedPoint], grid_max_x: float, grid_max_y: float) -> list[DetectedPoint]:
        if not points:
            return []
        x_values = [p.x for p in points]
        y_values = [p.y for p in points]
        if self._origin_image:
            origin_x, origin_y = self._origin_in_detected_coords()

            max_x = max(x_values)
            min_x = min(x_values)
            max_y = max(y_values)
            min_y = min(y_values)

            span_x_pos = max_x - origin_x
            span_x_neg = origin_x - min_x
            if span_x_pos >= span_x_neg:
                x_dir = 1.0
                x_span = max(span_x_pos, 1e-9)
            else:
                x_dir = -1.0
                x_span = max(span_x_neg, 1e-9)

            span_y_pos = max_y - origin_y
            span_y_neg = origin_y - min_y
            if span_y_pos >= span_y_neg:
                y_dir = 1.0
                y_span = max(span_y_pos, 1e-9)
            else:
                y_dir = -1.0
                y_span = max(span_y_neg, 1e-9)
        else:
            origin_x = min(x_values)
            origin_y = min(y_values)
            x_dir = 1.0
            y_dir = 1.0
            x_span = max(max(x_values) - origin_x, 1e-9)
            y_span = max(max(y_values) - origin_y, 1e-9)
        scaled: list[DetectedPoint] = []
        for point in points:
            if x_dir > 0:
                x_grid = ((point.x - origin_x) / x_span) * grid_max_x
            else:
                x_grid = ((origin_x - point.x) / x_span) * grid_max_x

            if y_dir > 0:
                y_grid = ((point.y - origin_y) / y_span) * grid_max_y
            else:
                y_grid = ((origin_y - point.y) / y_span) * grid_max_y
            x_grid = min(max(x_grid, 0.0), grid_max_x)
            y_grid = min(max(y_grid, 0.0), grid_max_y)
            scaled.append(DetectedPoint(float(x_grid), float(y_grid), point.area))
        return scaled

    def _exclude_special_points(self, points: list[DetectedPoint]) -> list[DetectedPoint]:
        filtered = list(points)
        for special in (self._origin_image, self._limit_image):
            if not filtered or special is None:
                continue
            special_x, special_y = self._point_in_detected_coords(special)
            closest_index = -1
            closest_distance = float("inf")
            for index, point in enumerate(filtered):
                dx = point.x - special_x
                dy = point.y - special_y
                distance = math.hypot(dx, dy)
                if distance < closest_distance:
                    closest_distance = distance
                    closest_index = index
            threshold = 12.0
            if closest_index >= 0 and closest_distance <= threshold:
                filtered = [p for i, p in enumerate(filtered) if i != closest_index]
        return filtered

    def _origin_in_detected_coords(self) -> tuple[float, float]:
        if self._origin_image is None or self._original_image is None:
            return 0.0, 0.0
        origin_x = float(self._origin_image[0])
        origin_y = float(self._original_image.height - 1 - self._origin_image[1])
        return origin_x, origin_y

    def _image_to_ctk_image(self, image: Image.Image) -> ctk.CTkImage:
        preview = image.copy()
        preview.thumbnail(self._preview_max_size(), Image.Resampling.LANCZOS)
        return ctk.CTkImage(light_image=preview, dark_image=preview, size=preview.size)

    def _update_preview_canvas(self, image: Image.Image) -> None:
        max_width, max_height = self._preview_max_size()
        scale = min(max_width / max(image.width, 1), max_height / max(image.height, 1))
        if scale <= 0:
            scale = 1.0
        new_width = max(1, int(round(image.width * scale)))
        new_height = max(1, int(round(image.height * scale)))
        preview = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        self._preview_image_size = preview.size
        self._preview_scale = (
            preview.size[0] / max(image.width, 1),
            preview.size[1] / max(image.height, 1),
        )
        photo = ImageTk.PhotoImage(preview)
        self._preview_photo = photo
        self.preview_canvas.delete("all")
        self.preview_canvas.create_image(0, 0, image=photo, anchor="nw")
        self._draw_origin_marker()
        self._crop_start = None
        self._crop_rect_id = None
        self._crop_bounds_image = None

    def _clamp_to_preview(self, x: int, y: int) -> tuple[int, int]:
        width, height = self._preview_image_size
        clamped_x = max(0, min(int(x), max(width - 1, 0)))
        clamped_y = max(0, min(int(y), max(height - 1, 0)))
        return clamped_x, clamped_y

    def _preview_to_image_coords(self, x: int, y: int) -> tuple[int, int]:
        scale_x, scale_y = self._preview_scale
        img_x = int(round(x / max(scale_x, 1e-9)))
        img_y = int(round(y / max(scale_y, 1e-9)))
        img_x = max(0, min(img_x, max(self._original_image.width - 1, 0)))
        img_y = max(0, min(img_y, max(self._original_image.height - 1, 0)))
        return img_x, img_y

    def _draw_origin_marker(self) -> None:
        self._clear_origin_marker()
        if self._origin_image is not None:
            self._origin_marker_id = self._draw_marker(self._origin_image, "#16A34A")

    def _draw_marker(self, image_point: tuple[int, int], color: str) -> int:
        scale_x, scale_y = self._preview_scale
        x = int(round(image_point[0] * scale_x))
        y = int(round(image_point[1] * scale_y))
        r = 6
        return self.preview_canvas.create_oval(x - r, y - r, x + r, y + r, outline=color, width=2)

    def _clear_origin_marker(self) -> None:
        if self._origin_marker_id is not None:
            self.preview_canvas.delete(self._origin_marker_id)
            self._origin_marker_id = None

    def _preview_max_size(self) -> tuple[int, int]:
        width = int(self.preview_canvas.winfo_width() or 0)
        height = int(self.preview_canvas.winfo_height() or 0)
        if width <= 10:
            width = 640
        if height <= 10:
            height = 260
        return max(1, width - 24), max(1, height - 24)

