from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Iterable
import tempfile

import svgwrite

from logic.image_processing import DetectedPoint
from logic.regression import RegressionResult
from svg2gcode.__main__ import svg2gcode as svg2gcode_cli


def build_points_svg(
    points: Iterable[DetectedPoint],
    width: int,
    height: int,
    point_radius: float = 6.0,
    mirror_xy: bool = True,
) -> str:
    dwg = svgwrite.Drawing(size=(width, height), viewBox=f"0 0 {width} {height}")
    dwg.add(dwg.rect(insert=(0, 0), size=("100%", "100%"), fill="white"))
    for index, point in enumerate(points, start=1):
        svg_y = (height - 1) - float(point.y)
        svg_x = float(point.x)
        if mirror_xy:
            svg_x = (width - 1) - svg_x
            svg_y = (height - 1) - svg_y
        dwg.add(
            dwg.circle(
                center=(float(svg_x), float(svg_y)),
                r=point_radius,
                id=f"p{index}",
                stroke="#DC2626",
                stroke_width=2,
                fill="#F87171",
            )
        )
    return dwg.tostring()


def build_regression_svg(
    result: RegressionResult,
    width_cm: float = 4.0,
    height_cm: float = 4.0,
    grid_max_x: float = 8.0,
    grid_max_y: float = 8.0,
    mirror_x: bool = False,
    mirror_y: bool = True,
) -> str:
    """Generate a minimal SVG containing only the regression line (no background, no points)."""
    x_values = [float(value) for value in result.x_fit]
    y_values = [float(value) for value in result.y_fit]
    if len(x_values) < 2 or len(y_values) < 2:
        raise ValueError("No hay datos de regresión para exportar a SVG.")

    x_span = max(grid_max_x, 1e-9)
    y_span = max(grid_max_y, 1e-9)
    width_mm = width_cm * 10.0
    height_mm = height_cm * 10.0

    points = []
    for x_val, y_val in zip(x_values, y_values):
        x_val = min(max(x_val, 0.0), grid_max_x)
        y_val = min(max(y_val, 0.0), grid_max_y)
        x_mm = (x_val / x_span) * width_mm
        y_mm = (y_val / y_span) * height_mm
        if mirror_x:
            x_mm = width_mm - x_mm
        if mirror_y:
            y_mm = height_mm - y_mm
        x_mm = min(max(x_mm, 0.0), width_mm)
        y_mm = min(max(y_mm, 0.0), height_mm)
        points.append((x_mm, y_mm))

    path_parts = []
    for i, (x_mm, y_mm) in enumerate(points):
        cmd = "M" if i == 0 else "L"
        path_parts.append(f"{cmd} {x_mm:.3f} {y_mm:.3f}")
    path_d = " ".join(path_parts)

    dwg = svgwrite.Drawing(size=(f"{width_cm}cm", f"{height_cm}cm"), viewBox=f"0 0 {width_mm} {height_mm}")
    dwg.add(dwg.path(d=path_d, fill="none", stroke="#000000", stroke_width=1))
    return dwg.tostring()


def save_svg(svg_content: str, path: str | Path) -> Path:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(svg_content, encoding="utf-8")
    return file_path


def convert_svg_file_to_gcode(
    svg_path: str | Path,
    gcode_path: str | Path,
    feed_rate: int = 1200,
    travel_rate: int = 3000,
    max_x: float = 60.0,
    max_y: float = 70.0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> Path:
    svg_file = Path(svg_path)
    gcode_file = Path(gcode_path)
    gcode_file.parent.mkdir(parents=True, exist_ok=True)

    limit_x = max_x
    limit_y = max_y

    args = SimpleNamespace(
        svg=str(svg_file),
        gcode=str(gcode_file),
        showimage=False,
        selfcenter=False,
        pixelsize=1.0,
        imagespeed=800,
        cuttingspeed=feed_rate,
        imagepower=300,
        poweroffset=0,
        cuttingpower=850,
        passes=1,
        pass_depth=0.0,
        rapidmove=travel_rate // 100,
        noise=0,
        overscan=0,
        showoverscan=False,
        constantburn=True,
        origin=None,
        scale=None,
        rotate=0,
        splitfile=False,
        pathcut=True,
        nofill=False,
        xmaxtravel=int(limit_x),
        ymaxtravel=int(limit_y),
        color_coded="",
        fan=False,
    )

    result = svg2gcode_cli(args)
    if result != 0:
        raise ValueError("No se pudo convertir el SVG a G-code con svg2gcode.")
    # Add Z lift/work moves and return to origin at the end of the program
    raw_lines = gcode_file.read_text(encoding="utf-8").splitlines()
    z_lift = "G0 Z5.000"
    z_work = "G0 Z0.000"
    lowered = False

    def scale_xy_gcode_line(line: str) -> str:
        if scale_x == 1.0 and scale_y == 1.0:
            return line
        if not (line.startswith("G0 ") or line.startswith("G1 ")):
            return line
        parts = line.split()
        scaled: list[str] = [parts[0]]
        for part in parts[1:]:
            if part.startswith("X"):
                x_val = float(part[1:])
                scaled.append(f"X{x_val * scale_x:.3f}")
                continue
            if part.startswith("Y"):
                y_val = float(part[1:])
                scaled.append(f"Y{y_val * scale_y:.3f}")
                continue
            scaled.append(part)
        return " ".join(scaled)

    lines: list[str] = ["G21", "G92 X0.000 Y0.000 Z0.000", z_lift]
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped == "M2":
            continue
        if stripped.startswith("G0 X") or stripped.startswith("G0 Y") or stripped.startswith("G0 "):
            if lowered:
                lines.append(z_lift)
                lowered = False
            lines.append(scale_xy_gcode_line(stripped))
            continue
        if stripped.startswith("G1"):
            if not lowered:
                lines.append(z_work)
                lowered = True
            lines.append(scale_xy_gcode_line(stripped))
            continue
        lines.append(scale_xy_gcode_line(stripped))

    lines.append(z_lift)
    lines.append("G0 X0.000 Y0.000 Z0.000")
    lines.append("M2")
    gcode_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return gcode_file


def convert_svg_to_gcode(svg_path: str | Path, output_path: str | Path | None = None) -> list[str]:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_dir_path = Path(temp_dir)
        gcode_path = temp_dir_path / "output.gcode"
        convert_svg_file_to_gcode(svg_path, gcode_path)
        gcode_lines = gcode_path.read_text(encoding="utf-8").splitlines(True)

        if output_path is not None:
            Path(output_path).write_text("".join(gcode_lines), encoding="utf-8")

        return gcode_lines