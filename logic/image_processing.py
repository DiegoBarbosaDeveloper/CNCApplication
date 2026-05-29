from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw


@dataclass(frozen=True)
class DetectedPoint:
    x: float
    y: float
    area: int


def load_image(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def detect_points(image: Image.Image, min_area: int = 25) -> list[DetectedPoint]:
    grayscale = image.convert("L")
    width, height = grayscale.size
    pixels = grayscale.load()
    threshold = _otsu_threshold(grayscale)

    binary = [[pixels[x, y] <= threshold for x in range(width)] for y in range(height)]
    visited = [[False for _ in range(width)] for _ in range(height)]
    points: list[DetectedPoint] = []

    for y in range(height):
        for x in range(width):
            if visited[y][x] or not binary[y][x]:
                continue

            component = _collect_component(binary, visited, x, y)
            if len(component) < min_area:
                continue

            x_sum = sum(point[0] for point in component)
            y_sum = sum(point[1] for point in component)
            centroid_x = x_sum / len(component)
            centroid_y = y_sum / len(component)
            points.append(DetectedPoint(float(centroid_x), float(height - 1 - centroid_y), len(component)))

    points.sort(key=lambda point: (point.x, point.y))
    return points


def build_overlay(image: Image.Image, points: Iterable[DetectedPoint]) -> Image.Image:
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    width, height = overlay.size

    for index, point in enumerate(points, start=1):
        x = float(point.x)
        y = float(height - 1 - point.y)
        radius = 8
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=(220, 38, 38), width=3)
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(220, 38, 38))
        draw.text((x + 10, y - 10), str(index), fill=(30, 41, 59))

    return overlay


def _collect_component(binary: list[list[bool]], visited: list[list[bool]], start_x: int, start_y: int) -> list[tuple[int, int]]:
    height = len(binary)
    width = len(binary[0]) if height else 0
    queue: deque[tuple[int, int]] = deque([(start_x, start_y)])
    visited[start_y][start_x] = True
    component: list[tuple[int, int]] = []

    while queue:
        x, y = queue.popleft()
        component.append((x, y))

        for delta_y in (-1, 0, 1):
            for delta_x in (-1, 0, 1):
                if delta_x == 0 and delta_y == 0:
                    continue

                next_x = x + delta_x
                next_y = y + delta_y
                if not (0 <= next_x < width and 0 <= next_y < height):
                    continue
                if visited[next_y][next_x] or not binary[next_y][next_x]:
                    continue

                visited[next_y][next_x] = True
                queue.append((next_x, next_y))

    return component


def _otsu_threshold(image: Image.Image) -> int:
    histogram = image.histogram()
    total = sum(histogram)
    sum_total = sum(index * value for index, value in enumerate(histogram))
    sum_background = 0.0
    weight_background = 0.0
    max_variance = -1.0
    threshold = 127

    for value, count in enumerate(histogram):
        weight_background += count
        if weight_background == 0:
            continue

        weight_foreground = total - weight_background
        if weight_foreground == 0:
            break

        sum_background += value * count
        mean_background = sum_background / weight_background
        mean_foreground = (sum_total - sum_background) / weight_foreground
        variance_between = weight_background * weight_foreground * (mean_background - mean_foreground) ** 2

        if variance_between > max_variance:
            max_variance = variance_between
            threshold = value

    return threshold